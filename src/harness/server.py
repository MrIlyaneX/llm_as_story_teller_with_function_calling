"""Асинхронная генерация в отдельном процессе"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from multiprocessing import Process, Queue
from queue import Empty
from typing import Any, Protocol

from .parsers import Reply, ToolParser, parse_reply


@dataclass(slots=True)
class Request:
    """Все сообщение до EOS или только первый вызов с закрывающим тегом

    full = {"max_tokens": 128}
    first = dict(full, stop=["</tool_call>"], include_stop_str_in_output=True)
    Request("1", messages, tools, sampling=full)
    Request("2", messages, tools, sampling=first)
    """

    request_id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    template_kwargs: dict[str, Any] = field(default_factory=dict)


class Model(Protocol):
    def start(self) -> None: ...
    async def async_generate(self, request: Request) -> tuple[str, str | None]: ...
    def shutdown(self) -> None: ...


class ModelServer(Process):
    """Принимает Request и возвращает пары (request_id, Reply) по мере готовности"""

    def __init__(self, model: Model, parser: ToolParser, max_concurrent: int = 4):
        super().__init__()
        if max_concurrent < 1:
            raise ValueError("Нужен хотя бы один обработчик")
        self.model = model
        self.parser = parser
        self.max_concurrent = max_concurrent
        self.input_queue: Queue[Request | None] = Queue()
        self.output_queue: Queue[tuple[str, Reply]] = Queue()

    def run(self) -> None:
        asyncio.run(self._serve())

    def receive(self, timeout: float) -> tuple[str, Reply]:
        try:
            return self.output_queue.get(timeout=timeout)
        except Empty:
            if self.exitcode is not None:
                reason = f"Процесс модели завершен, код {self.exitcode}"
                raise ChildProcessError(reason) from None
            raise TimeoutError(f"За {timeout} с ответ не получен") from None

    def stop(self, timeout: float = 10) -> None:
        if not self.is_alive():
            return
        for _ in range(self.max_concurrent):
            self.input_queue.put(None)
        self.join(timeout)
        if self.is_alive():
            self.terminate()
            self.join(timeout)
            raise TimeoutError("Процесс модели не завершился штатно")

    async def _serve(self) -> None:
        self.failure: Reply | None = None
        try:
            self.model.start()
        except Exception as error:
            self.failure = Reply("fatal", error=f"Запуск модели: {error}"[:240])

        started = self.failure is None
        try:
            await asyncio.gather(*(self._worker() for _ in range(self.max_concurrent)))
        finally:
            if started:
                self.model.shutdown()

    async def _worker(self) -> None:
        while (request := await asyncio.to_thread(self.input_queue.get)) is not None:
            if self.failure is not None:
                self.output_queue.put((request.request_id, self.failure))
                continue
            try:
                raw, finish = await self.model.async_generate(request)
                reply = parse_reply(raw, self.parser, finish, tools=bool(request.tools))
            except ChildProcessError as error:
                self.failure = reply = Reply("fatal", error=str(error)[:240])
            except Exception as error:
                reason = f"{type(error).__name__}: {error}".splitlines()[0]
                reply = Reply("error", error=reason[:240])
            self.output_queue.put((request.request_id, reply))
