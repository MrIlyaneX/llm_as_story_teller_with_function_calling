"""Обработка реплик от имени выбранного актора"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic, monotonic_ns
from typing import Any

from src.engine_v2 import GameSession

from .context import build_actor_context, tool_feedback
from .parsers import Reply
from .server import ModelServer, Request
from .tool_executor import Step, execute_tool
from .tools import tool_schemas


@dataclass(slots=True)
class Turn:
    steps: list[Step]
    stop: str


@dataclass(slots=True)
class Harness:
    """Один экземпляр на партию"""

    session: GameSession
    server: ModelServer
    prompt: str
    sampling: dict[str, Any]
    template_kwargs: dict[str, Any]
    max_steps: int
    timeout: float
    _lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock)
    _tools: list[dict[str, Any]] = field(init=False, default_factory=tool_schemas)

    async def handle(
        self,
        message: str,
        *,
        actor_id: int,
        on_step: Callable[[Step], None] | None = None,
    ) -> Turn:
        """Следующая реплика увидит состояние после завершения предыдущей"""
        async with self._lock:
            deadline = monotonic() + self.timeout
            steps: list[Step] = []
            history: list[dict[str, Any]] = [{"role": "user", "content": message}]
            correction = ""
            retried = False
            for _ in range(self.max_steps):
                request = self._request(actor_id, history, correction)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return Turn(steps, "timeout")
                future = asyncio.wrap_future(self.server.submit(request))
                try:
                    answer = await asyncio.wait_for(future, timeout=remaining)
                except asyncio.CancelledError:
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        raise
                    steps.append(Step(request, Reply("error", error="Запрос отменен")))
                    return Turn(steps, "cancelled")
                except TimeoutError:
                    steps.append(
                        Step(request, Reply("error", error="Время хода истекло"))
                    )
                    return Turn(steps, "timeout")

                step = execute_tool(self.session, actor_id, request, answer)
                steps.append(step)
                if on_step is not None:
                    on_step(step)
                reply = step.reply
                if step.result is not None:
                    content = tool_feedback(
                        self.session.game.state, actor_id, step.result
                    )
                    history.extend(_feedback(request.request_id, reply, content))
                    correction = ""
                    continue

                if reply.status in ("invalid", "truncated", "empty") and not retried:
                    retried = True
                    reason = reply.error or "Нет полного ответа"
                    correction = (
                        f"\nОтвет отклонен: {reason}. Исправь формат одного шага."
                    )
                    continue
                return Turn(steps, reply.status)

            return Turn(steps, "limit")

    def _request(
        self, actor_id: int, history: list[dict[str, Any]], correction: str
    ) -> Request:
        context = build_actor_context(self.session.game, actor_id)
        system = f"{self.prompt}\n\n{context}{correction}"
        return Request(
            request_id=str(monotonic_ns()),
            messages=[{"role": "system", "content": system}, *history],
            tools=self._tools,
            sampling=self.sampling,
            template_kwargs=self.template_kwargs,
        )


def _feedback(request_id: str, reply: Reply, content: str) -> list[dict[str, Any]]:
    """Связать предложение модели с фактическим ответом движка"""
    (call,) = reply.tool_calls
    return [
        {
            "role": "assistant",
            "content": reply.text,
            "tool_calls": [{"type": "function", "id": request_id, "function": call}],
        },
        {
            "role": "tool",
            "name": call["name"],
            "tool_call_id": request_id,
            "content": content,
        },
    ]
