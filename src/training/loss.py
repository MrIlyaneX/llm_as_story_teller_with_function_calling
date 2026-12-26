from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from transformers import Trainer

NORMALIZATION = "mean_dialogue_mean_assistant_token_ce"


def prediction_positions(labels: torch.Tensor) -> torch.Tensor:
    """Позиции, предсказывающие обучаемый следующий токен хотя бы одной строки."""
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError("Expected labels with shape [dialogues, sequence>=2]")
    return torch.where(labels[:, 1:].ne(-100).any(dim=0))[0]


def dialogue_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Средняя CE следующего токена внутри диалога, исключая labels=-100.

    Логит в позиции p предсказывает labels[p+1], а не labels[p]. Объединение
    позиций позволяет обучать разные фрагменты assistant в разных строках.
    """
    targets = labels[:, 1:]
    if positions is None:
        if logits.shape[:2] != labels.shape:
            raise ValueError("Full logits must align with unshifted labels")
        predictions = logits[:, :-1]
    else:
        expected = prediction_positions(labels)
        positions = positions.to(expected.device)
        if not torch.equal(positions, expected):
            raise ValueError("Selected positions must cover all assistant targets")
        if logits.shape[:2] != (labels.shape[0], positions.numel()):
            raise ValueError("Selected logits do not align with prediction positions")
        predictions = logits
        targets = targets[:, positions]
    counts = targets.ne(-100).sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("Every dialogue must have a supervised next-token target")
    losses = F.cross_entropy(
        predictions.float().reshape(-1, predictions.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(targets.shape)
    return losses.sum(dim=1) / counts


class DialogueTrainer(Trainer):
    """Trainer с нормировкой по диалогам фактической группы накопления градиента.

    Transformers 5.20.2 заранее получает всю группу, включая неполную последнюю.
    Стандартный счётчик считает токены, поэтому недостаточно заменить compute_loss:
    здесь изменены и счётчик, и усреднение. Accelerate должен сохранять GAS=1,
    как и настраивает эта версия Trainer.

    Поддерживается один процесс и одно устройство. Параллельное обучение запрещено,
    пока его общая нормировка по диалогам не проверена отдельно.
    """

    loss_is_scaled_for_ga = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if (
            self.compute_loss_func is not None
            or self.label_smoother is not None
            or self.args.use_liger_kernel
        ):
            raise ValueError("DialogueTrainer owns the loss; no custom/smoothed loss")
        if (
            self.accelerator.num_processes != 1
            or self.args.n_gpu > 1
            or self.is_deepspeed_enabled
            or self.is_fsdp_enabled
            or self.get_tp_size() != 1
            or self.get_cp_size() != 1
            or self.get_sp_size() != 1
        ):
            raise ValueError("DialogueTrainer currently supports one process/device")
        if self.accelerator.gradient_accumulation_steps != 1:
            raise ValueError("Accelerate GAS must be 1; Trainer handles accumulation")
        # Счётчик токенов и labels не передаются во встроенный loss модели.
        self.model_accepts_loss_kwargs = False

    def _get_num_items_in_batch(
        self, batch_samples: list, device: torch.device
    ) -> torch.Tensor | None:
        if not batch_samples:
            return None
        counts = []
        for batch in batch_samples:
            labels = batch["labels"]
            valid = labels[:, 1:].ne(-100).any(dim=1)
            if not torch.all(valid):
                raise ValueError("An accumulation group contains an empty dialogue")
            counts.append(valid.sum().to(device))
        return torch.stack(counts).sum()

    def get_batch_samples(
        self, epoch_iterator: Iterator, num_batches: int, device: torch.device
    ) -> tuple[list, torch.Tensor | None]:
        # Сохраняем получение всей группы, в том числе неполной, меняя лишь счётчик.
        return super().get_batch_samples(epoch_iterator, num_batches, device)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels")
        positions = model_inputs.get("logits_to_keep")
        outputs = model(**model_inputs)
        losses = dialogue_losses(outputs.logits, labels, positions)
        denominator = (
            num_items_in_batch if num_items_in_batch is not None else len(losses)
        )
        if torch.as_tensor(denominator).item() < len(losses):
            raise ValueError("Group dialogue count is smaller than the microbatch")
        loss = losses.sum() / denominator
        return (loss, outputs) if return_outputs else loss
