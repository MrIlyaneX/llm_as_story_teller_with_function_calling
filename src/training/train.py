import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    enable_full_determinism,
    set_seed,
)

from src.config import ROOT, load_config
from src.datagen import load_data
from src.training.data import DialogueCollator, encode_split
from src.training.loss import NORMALIZATION, DialogueTrainer


def train(cfg: dict) -> Path:
    settings = cfg["training"]
    if settings["loss_normalization"] != "dialogue_mean":
        raise ValueError(
            "Only training.loss_normalization=dialogue_mean is implemented"
        )
    output = ROOT / settings["output"]
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty training.output: {output}")
    arguments = dict(settings["arguments"])
    if arguments.get("full_determinism", False):
        enable_full_determinism(arguments["seed"])
    else:
        set_seed(arguments["seed"])
    # Выборочные логиты проверены для LFM2 и LFM3. Для другой архитектуры опцию
    # нужно отключить, пока не проверено поведение её logits_to_keep.
    if settings["selective_logits"] and cfg["model"]["type"] not in {"lfm2", "lfm3"}:
        raise ValueError("selective_logits is verified only for lfm2/lfm3")
    loading = {
        "local_files_only": settings["local_files_only"],
        "trust_remote_code": settings["trust_remote_code"],
    }
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["id"], **loading)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows, validation_rows = load_data(ROOT / settings["data"])
    train_data, train_metadata = encode_split(
        train_rows,
        tokenizer,
        cfg["model"]["template_kwargs"],
        settings["max_length"],
        settings["percent"],
        settings["data_seed"],
    )
    validation_data, validation_metadata = encode_split(
        validation_rows,
        tokenizer,
        cfg["model"]["template_kwargs"],
        settings["max_length"],
        100,
        settings["data_seed"],
    )
    model_kwargs = dict(settings["model_kwargs"])
    if isinstance(model_kwargs.get("dtype"), str):
        model_kwargs["dtype"] = getattr(torch, model_kwargs["dtype"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["id"], **loading, **model_kwargs
    )
    if settings["max_length"] > model.config.max_position_embeddings:
        raise ValueError("training.max_length exceeds the model context")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**settings["lora"]))
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), output / "settings.yaml")
    metadata = {
        "loss_normalization": NORMALIZATION,
        "optimizer_denominator": "dialogues_in_actual_accumulation_group",
        "validation_denominator": "dialogues_in_validation_split",
        "train": train_metadata,
        "validation": validation_metadata,
        "package_versions": {
            package: version(package)
            for package in ("transformers", "torch", "accelerate", "peft")
        },
        "data_sources": {
            split: str((ROOT / settings["data"] / f"{split}.jsonl").resolve())
            for split in ("train", "validation")
        },
    }
    (output / "data_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    arguments.update(
        output_dir=str(output),
        remove_unused_columns=False,
        prediction_loss_only=True,
        label_names=["labels"],
    )
    trainer = DialogueTrainer(
        model=model,
        args=TrainingArguments(**arguments),
        train_dataset=train_data,
        eval_dataset=validation_data,
        processing_class=tokenizer,
        data_collator=DialogueCollator(tokenizer, settings["selective_logits"]),
    )
    metrics = {}
    if settings["evaluate_before"]:
        metrics["base_validation"] = trainer.evaluate()
    metrics["train"] = trainer.train().metrics
    metrics["validation"] = trainer.evaluate()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    trainer.save_state()
    (output / "metrics.json").write_text(
        json.dumps({"loss_normalization": NORMALIZATION, **metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    arguments = parser.parse_args()
    print(train(load_config(arguments.config)))


if __name__ == "__main__":
    main()
