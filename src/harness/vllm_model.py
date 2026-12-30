"""Адаптер vLLM для процесса генерации"""

from typing import Any

from vllm import AsyncEngineArgs, SamplingParams
from vllm.renderers.params import ChatParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import EngineDeadError

from .server import Request


class VLLMModel:
    def __init__(self, model_name: str, **engine: Any):
        self.settings = {"model": model_name, "dtype": "bfloat16", **engine}

    def start(self) -> None:
        self.model = AsyncLLM.from_engine_args(AsyncEngineArgs(**self.settings))

    def shutdown(self) -> None:
        self.model.shutdown()

    async def async_generate(self, request: Request) -> tuple[str, str | None]:
        if request.sampling.get("n", 1) != 1:
            raise ValueError("Ожидается один ответ на запрос")

        options = dict(
            request.template_kwargs, tools=request.tools, add_generation_prompt=True
        )
        _, (prompt,) = await self.model.renderer.render_chat_async(
            [request.messages], ChatParams(chat_template_kwargs=options)
        )
        params = SamplingParams(
            **request.sampling, output_kind=RequestOutputKind.FINAL_ONLY
        )
        try:
            async for output in self.model.generate(prompt, params, request.request_id):
                answer = output.outputs[0]
                return answer.text, answer.finish_reason
        except EngineDeadError as error:
            raise ChildProcessError(str(error)) from error
        return "", None
