"""Асинхронная генерация в отдельном процессе"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass, field
from multiprocessing import Event, Process, Queue
from queue import Empty
from threading import Lock, Thread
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
    """Возвращает Future для каждого запроса и раздает ответы по request_id"""

    def __init__(self, model: Model, parser: ToolParser, max_concurrent: int = 4):
        super().__init__()
        if max_concurrent < 1:
            raise ValueError("Нужен хотя бы один обработчик")
        self.model = model
        self.parser = parser
        self.max_concurrent = max_concurrent
        self._ready = Event()
        self._requests: Queue[Request | None] = Queue()
        self._replies: Queue[tuple[str, Reply]] = Queue()

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self.is_alive() and self._terminal_reply is None

    def run(self) -> None:
        asyncio.run(self._serve())

    def start(self) -> None:
        super().start()
        # При гибели процесса не ждем отправки оставшихся запросов в пустой канал
        self._requests.cancel_join_thread()
        # Поток и Future живут только у родителя
        self._lock = Lock()
        self._pending: dict[str, Future[Reply]] = {}
        self._terminal_reply: Reply | None = None
        self._reader = Thread(target=self._dispatch, daemon=True)
        self._reader.start()

    def submit(self, request: Request) -> Future[Reply]:
        """ID занят до получения ответа, даже если клиент прекратил ожидание"""
        if self.pid is None:
            raise RuntimeError("Сначала запустите сервер модели")
        future: Future[Reply] = Future()
        with self._lock:
            if self._terminal_reply is not None:
                future.set_result(self._terminal_reply)
            elif request.request_id in self._pending:
                raise ValueError(f"Запрос {request.request_id} уже выполняется")
            else:
                self._pending[request.request_id] = future
                self._requests.put(request)
        return future

    def _dispatch(self) -> None:
        while True:
            try:
                key, reply = self._replies.get(timeout=0.1)
            except Empty:
                if self.exitcode is None:
                    continue
                reason = f"Процесс модели завершен, код {self.exitcode}"
                self._finish(Reply("fatal", error=reason))
                return
            if reply.status == "fatal":
                self._finish(reply)
                continue
            with self._lock:
                future = self._pending.pop(key, None)
            if future is not None and future.set_running_or_notify_cancel():
                future.set_result(reply)

    def _finish(self, failure: Reply | None = None) -> None:
        with self._lock:
            if self._terminal_reply is not None:
                return
            self._terminal_reply = failure or Reply("fatal", error="Сервер остановлен")
            pending, self._pending = self._pending, {}
        for future in pending.values():
            if failure is None:
                future.cancel()
            if future.set_running_or_notify_cancel():
                future.set_result(self._terminal_reply)

    def stop(self, timeout: float = 10) -> None:
        if self.pid is None:
            return
        self._finish()
        if self.is_alive():
            for _ in range(self.max_concurrent):
                self._requests.put(None)
            self.join(timeout)
        forced = self.is_alive()
        if forced:
            self.terminate()
            self.join(timeout)
        self._reader.join(timeout)
        if forced:
            raise TimeoutError("Процесс модели не завершился штатно")

    async def _serve(self) -> None:
        self.failure: Reply | None = None
        try:
            self.model.start()
            self._ready.set()
        except Exception as error:
            self.failure = Reply("fatal", error=f"Запуск модели: {error}"[:240])

        started = self.failure is None
        try:
            await asyncio.gather(*(self._worker() for _ in range(self.max_concurrent)))
        finally:
            self._ready.clear()
            if started:
                self.model.shutdown()

    async def _worker(self) -> None:
        while (request := await asyncio.to_thread(self._requests.get)) is not None:
            if self.failure is not None:
                self._replies.put((request.request_id, self.failure))
                continue
            try:
                raw, finish = await self.model.async_generate(request)
                reply = parse_reply(raw, self.parser, finish, tools=bool(request.tools))
            except ChildProcessError as error:
                self.failure = reply = Reply("fatal", error=str(error)[:240])
            except Exception as error:
                reason = f"{type(error).__name__}: {error}".splitlines()[0]
                reply = Reply("error", error=reason[:240])
            self._replies.put((request.request_id, reply))
