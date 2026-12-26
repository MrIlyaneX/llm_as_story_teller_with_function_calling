"""Чтение данных без импорта GPU-библиотек и изменения исходных сообщений."""

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"


def load_rows(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_rows(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def calls(message: dict) -> list[dict]:
    result = []
    for native in message.get("tool_calls") or []:
        function = deepcopy(native["function"])
        if isinstance(function["arguments"], str):
            function["arguments"] = json.loads(function["arguments"])
        result.append(function)
    return result


def tool_contracts(row: dict) -> set[tuple[str, str]]:
    definitions = {tool["function"]["name"]: tool["function"] for tool in row["tools"]}
    return {
        (
            call["name"],
            json.dumps(definitions[call["name"]]["parameters"], sort_keys=True),
        )
        for message in row["messages"]
        for call in calls(message)
    }


def load_data(data_dir: str | Path = DATA) -> tuple[list[dict], list[dict]]:
    return (
        load_rows(Path(data_dir) / "train.jsonl"),
        load_rows(Path(data_dir) / "validation.jsonl"),
    )
