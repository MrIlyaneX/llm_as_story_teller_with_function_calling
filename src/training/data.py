import json
import math
import re
from collections import Counter
from copy import deepcopy
from random import Random
from typing import Any

import torch
from transformers import DataCollatorForSeq2Seq
from transformers.utils.chat_template_utils import render_jinja_template

from src.training.loss import NORMALIZATION, prediction_positions


def masked_template(template: str) -> str:
    """Использовать нативную разметку generation или разметить единственный цикл.

    Обёртка не меняет ни одного символа результата. Неоднозначный шаблон вызывает
    ошибку, чтобы случайно не включить в обучение текст user или tool.
    """
    if re.search(r"{%[-+]?\s*generation\b", template):
        return template
    stack, loops = [], []
    for tag in re.finditer(r"{%[-+]?\s*(for\b.*?|endfor)\s*[-+]?%}", template):
        expression = tag.group(1).strip().rstrip("-+").strip()
        if expression.startswith("for "):
            stack.append((tag, expression))
        else:
            if not stack:
                raise ValueError("Unbalanced chat-template loop")
            opening, expression = stack.pop()
            if expression in {
                "for message in messages",
                "for message in loop_messages",
            }:
                loops.append((opening.end(), tag.start()))
    if len(loops) != 1:
        raise ValueError(
            "Chat template needs native generation spans or one message loop"
        )
    start, end = loops[0]
    body = template[start:end]
    wrapped = (
        "{% if message.role == 'assistant' %}{% generation %}"
        + body
        + "{% endgeneration %}{% else %}"
        + body
        + "{% endif %}"
    )
    return template[:start] + wrapped + template[end:]


def encode_dialogue(
    row: dict, tokenizer: Any, template_kwargs: dict
) -> dict[str, list[int]]:
    messages = deepcopy(row["messages"])
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(function["arguments"])
    original = tokenizer.get_chat_template()
    template = masked_template(original)
    kwargs = {
        **template_kwargs,
        "tools": row.get("tools") or None,
        "add_generation_prompt": False,
    }
    rendered = tokenizer.apply_chat_template(
        messages, chat_template=original, tokenize=False, **kwargs
    )
    tracked = tokenizer.apply_chat_template(
        messages, chat_template=template, tokenize=False, **kwargs
    )
    if rendered != tracked:
        raise ValueError("Assistant masking changed native chat-template output")
    # В HF 5.20.2 char_to_token(end-1) может вернуть None на конечном пробеле;
    # тогда маска ошибочно продолжается до конца диалога. Используем те же
    # символьные границы generation, проверяя попадание токена внутрь фрагмента.
    rendered_spans, spans = render_jinja_template(
        conversations=[messages],
        chat_template=template,
        return_assistant_tokens_mask=True,
        **{**tokenizer.special_tokens_map, **kwargs},
    )
    if rendered_spans != [rendered]:
        raise ValueError("Tracked character spans changed native chat text")
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    native_ids = tokenizer.apply_chat_template(messages, return_dict=False, **kwargs)
    if encoded["input_ids"] != native_ids:
        raise ValueError("Offset tokenization differs from native chat tokenization")
    ids = encoded["input_ids"]
    mask = [
        int(
            end > start
            and any(left <= start and end <= right for left, right in spans[0])
        )
        for start, end in encoded["offset_mapping"]
    ]
    if len(ids) != len(mask) or not any(mask[1:]):
        raise ValueError("Dialogue has no assistant next-token targets")
    return {
        "input_ids": ids,
        "attention_mask": encoded["attention_mask"],
        "labels": [token if keep else -100 for token, keep in zip(ids, mask)],
    }


def encode_split(
    rows: list[dict],
    tokenizer: Any,
    template_kwargs: dict,
    max_length: int,
    percent: int,
    seed: int,
) -> tuple[list[dict], dict]:
    if not 0 < percent <= 100:
        raise ValueError("Training percent must be in (0, 100]")
    encoded, too_long = [], set()
    for index, row in enumerate(rows):
        group = str(row.get("group", f"row:{index}"))
        feature = encode_dialogue(row, tokenizer, template_kwargs)
        if len(feature["input_ids"]) > max_length:
            too_long.add(group)
        encoded.append((group, feature))
    eligible = sorted({group for group, _ in encoded} - too_long)
    Random(seed).shuffle(eligible)
    count = max(1, math.floor(len(eligible) * percent / 100))
    selected = eligible[:count]
    selected_set = set(selected)
    features = [feature for group, feature in encoded if group in selected_set]
    if not features:
        raise ValueError("No eligible dialogues after length and group selection")
    assistant_counts = [
        sum(label != -100 for label in f["labels"][1:]) for f in features
    ]
    return features, {
        "loss_normalization": NORMALIZATION,
        "dialogues": len(features),
        "assistant_next_tokens": sum(assistant_counts),
        "assistant_tokens_per_dialogue": dict(Counter(assistant_counts)),
        "selection_unit": "group",
        "percent": percent,
        "data_seed": seed,
        "selected_groups": selected,
        "eligible_groups": len(eligible),
        "skipped_long_groups": sorted(too_long),
        "length_policy": "skip_entire_group_without_truncation",
    }


class DialogueCollator:
    """Замаскировать правое дополнение; выборочные логиты сохраняют сдвиг цели."""

    def __init__(self, tokenizer: Any, selective_logits: bool = False) -> None:
        if tokenizer.padding_side != "right":
            raise ValueError("Dialogue SFT requires right padding")
        self.pad = DataCollatorForSeq2Seq(
            tokenizer, label_pad_token_id=-100, padding=True
        )
        self.selective_logits = selective_logits

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.pad(features)
        batch["labels"].masked_fill_(batch["attention_mask"].eq(0), -100)
        if self.selective_logits:
            batch["logits_to_keep"] = prediction_positions(batch["labels"])
        return batch
