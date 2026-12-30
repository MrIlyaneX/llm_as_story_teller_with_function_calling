"""Партия из начального снимка на локальной модели"""

import argparse
import asyncio
import sys
from multiprocessing import set_start_method
from pathlib import Path

from src.config import ROOT, load_config
from src.engine_v2 import GameSession
from src.engine_v2.storage.run_file import RunFile

from .harness import Harness
from .parsers import parse_lfm3, parse_qwen
from .server import ModelServer
from .vllm_model import VLLMModel


def play(harness: Harness, actor_id: int, messages: list[str]) -> int:
    if not messages:
        print("Введите реплику. Пустая строка завершит партию.")
    with asyncio.Runner() as runner:
        for line in messages or sys.stdin:
            message = line.strip()
            if not message:
                break
            turn = runner.run(harness.handle(message, actor_id=actor_id))
            for step in turn.steps:
                print("Модель", step.reply.status, step.reply.error or step.reply.raw)
                if step.result is not None:
                    print("Движок", step.result.model_dump_json(exclude_defaults=True))
            print("Остановка", turn.stop)
            if turn.stop not in ("text", "no_call"):
                return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", choices=("qwen", "lfm3"), required=True)
    parser.add_argument("--save", type=Path, help="Новый файл прохождения")
    parser.add_argument("messages", nargs="*", help="Реплики игрока по порядку")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run = RunFile.model_validate_json((ROOT / cfg["world"]).read_bytes())
    session = GameSession(run.initial)
    model = VLLMModel(cfg["models"][args.model], **cfg["engine"])
    server = ModelServer(model, parse_qwen if args.model == "qwen" else parse_lfm3)
    server.start()
    try:
        harness = Harness(session, server, **cfg["turn"])
        status = play(harness, cfg["actor_id"], args.messages)
        if args.save:
            with args.save.open("x", encoding="utf-8") as out:
                out.write(RunFile.from_session(session).model_dump_json(indent=2))
        return status
    finally:
        server.stop()


if __name__ == "__main__":
    set_start_method("spawn", force=True)
    raise SystemExit(main())
