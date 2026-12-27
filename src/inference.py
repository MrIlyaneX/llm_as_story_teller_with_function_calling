"""Загрузка модели и пакетная генерация через vLLM."""

from typing import Any

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import StructuredOutputsParams

from src.config import ROOT


def load_llm(settings: dict[str, Any]) -> LLM:
    return LLM(**settings)


def adapter_request(model: dict[str, Any]) -> LoRARequest | None:
    """Подключить сохранённый адаптер к запросу, не меняя базовую модель."""
    if not model.get("lora_path"):
        return None
    path = ROOT / model["lora_path"]
    return LoRARequest(path.name, model["lora_id"], str(path))


def generate_batch(
    llm: LLM,
    conversations: list[list[dict[str, Any]]],
    sampling: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    template_kwargs: dict[str, Any] | None = None,
    schema: dict[str, Any] | None = None,
    lora_request: LoRARequest | None = None,
) -> list[list[str]]:
    options = dict(sampling)
    options["skip_special_tokens"] = tools is None
    if schema:
        options["structured_outputs"] = StructuredOutputsParams(json=schema)
    outputs = llm.chat(
        conversations,
        sampling_params=SamplingParams(**options),
        tools=tools,
        chat_template_kwargs=template_kwargs or {},
        lora_request=lora_request,
    )
    if tools is None:
        return [[candidate.text for candidate in output.outputs] for output in outputs]
    tokenizer = llm.get_tokenizer()
    eos = tokenizer.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    texts = []
    for output in outputs:
        variants = []
        for candidate in output.outputs:
            tokens = list(candidate.token_ids)
            while tokens and tokens[-1] in eos:
                tokens.pop()
            variants.append(tokenizer.decode(tokens, skip_special_tokens=False))
        texts.append(variants)
    return texts
