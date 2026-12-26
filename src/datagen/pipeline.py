import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from src.config import load_config
from src.datagen import ROOT, load_rows, save_rows
from src.engine import init_world, read_world, record_event
from src.inference import generate_batch, load_llm


def conversation(instruction: str, payload: dict) -> list[dict]:
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def tool_message(name: str, arguments: dict, call_id: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def training_trace(
    conversion: dict, material: dict, prompts: dict, language: str = "English"
) -> tuple[list[dict], dict]:
    """Техническая сцена и реальные результаты SQLite без новых событий истории."""
    if material["target"].get("tool_calls"):
        return [], {"ok": False, "error": "unresolved_source_tool_call"}
    user_turns = [m for m in material["history"] if m["role"] == "user"]
    if not user_turns:
        return [], {"ok": False, "error": "insufficient_context"}
    scene, actor = "scene", "player"
    entities = [
        {
            "id": actor,
            "description": "Technical user perspective.",
            "state": {"kind": "character", "scene_id": scene},
            "known_by": [actor],
        },
        {
            "id": scene,
            "description": conversion["context_text"],
            "state": {"kind": "scene"},
            "known_by": [],
        },
    ]
    with TemporaryDirectory(prefix="story_teller-data-") as temporary:
        database = Path(temporary) / "world.sqlite"
        init_world(database, entities)
        initial = read_world(database, f"{scene} {actor}", "world")
        messages = conversation(
            prompts["world_step"],
            {
                "evidence": {
                    "mode": "player_turn",
                    "output_language": language,
                    "scene_id": scene,
                    "actor_id": actor,
                    "player_action": user_turns[-1]["content"],
                    "event_trigger": None,
                    "context": initial,
                }
            },
        )
        # Исходный системный контекст доступен системе-писателю.
        # Он не становится автоматически доступным герою.
        read_args = {"query": scene, "perspective": "world"}
        read_result = read_world(database, **read_args)
        event = conversion["event"]
        write_args = {
            "base_version": read_result["world_version"],
            "scene_id": scene,
            "text": event["text"],
            "known_by": [actor],
            "changes": event["changes"],
        }
        write_result = record_event(database, call_id="write_1", **write_args)
    if not write_result["ok"]:
        return [], write_result
    for name, arguments, call_id, result in (
        ("read_world", read_args, "read_1", read_result),
        ("record_event", write_args, "write_1", write_result),
    ):
        messages.append(tool_message(name, arguments, call_id))
        messages.append(
            {
                "role": "tool",
                "name": name,
                "tool_call_id": call_id,
                "content": json.dumps({"evidence": result}, ensure_ascii=False),
            }
        )
    # Рассказчик запускается отдельно. Здесь учим только цикл работы с памятью.
    messages.append({"role": "assistant", "content": '{"calls":[]}'})
    return messages, write_result


def run(cfg: dict) -> Path:
    settings, prompts = cfg["datagen"], cfg["prompts"]
    input_dir, output_dir = ROOT / settings["input"], ROOT / settings["output"]
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), output_dir / "settings.yaml")
    # episodes.jsonl дублирует train/validation и не добавляется повторно.
    rows = [
        {**row, "split": split}
        for split in ("train", "validation")
        for row in load_rows(input_dir / f"{split}.jsonl")
    ]
    labels, inputs, evidence = [], [], []
    for row in rows:
        for turn, target in enumerate(row["messages"]):
            if target["role"] != "assistant":
                continue
            material = {
                "history": row["messages"][:turn],
                "target": target,
                "context_defaults": {
                    "scene_id": "scene",
                    "actor_id": "player",
                    "world_version": 0,
                    "known_entities": [
                        {
                            "id": "player",
                            "state": {"kind": "character", "scene_id": "scene"},
                        },
                        {"id": "scene", "state": {"kind": "scene"}},
                    ],
                },
            }
            identity = {
                key: row[key]
                for key in ("source", "source_row", "group", "family", "split")
                if key in row
            }
            labels.append({**identity, "turn": turn, "material": material})
            evidence.append(material)
            inputs.append(conversation(prompts["prepare_episode"], material))
    count = settings["candidates"]
    print(
        f"Эпизодов-источников: {len(rows)}; assistant-ходов: {len(labels)}; "
        f"вариантов FC-преобразования: {count * len(labels)}; "
        f"оценок: {count * len(labels) * len(settings['judges'])}."
    )
    print(
        "Максимум символов во входе Qwen: "
        f"{max(sum(len(m['content']) for m in item) for item in inputs)}. "
        "Контекст не обрезается; символы не равны токенам. "
        "Размещение Qwen3.5-9B на 16 GB зависит от квантизации и контекста."
    )
    llm = load_llm(cfg["qwen"]["engine"])
    generated = generate_batch(
        llm,
        inputs,
        {**cfg["qwen"]["sampling"], "n": count},
        template_kwargs=cfg["qwen"]["template_kwargs"],
        schema=cfg["schemas"]["episode"],
    )
    candidates, review_inputs = [], []
    for label, material, variants in zip(labels, evidence, generated):
        label["candidates"] = []
        for text in variants:
            candidate = {"conversion": json.loads(text), "reviews": []}
            label["candidates"].append(candidate)
            candidates.append(candidate)
            review_inputs.append(
                conversation(
                    prompts["prepare_review"],
                    {
                        "material": material,
                        "candidate": candidate["conversion"],
                    },
                )
            )
    save_rows(output_dir / "labels.jsonl", labels)
    print(
        "Статусы вариантов:",
        dict(Counter(item["conversion"]["status"] for item in candidates)),
    )
    for judge in settings["judges"]:
        reviews = generate_batch(
            llm,
            review_inputs,
            {**cfg["qwen"]["sampling"], **judge, "n": 1},
            template_kwargs=cfg["qwen"]["template_kwargs"],
            schema=cfg["schemas"]["episode_review"],
        )
        for candidate, texts in zip(candidates, reviews):
            candidate["reviews"].append({**judge, **json.loads(texts[0])})
        save_rows(output_dir / "labels.jsonl", labels)

    accepted = {"train": [], "validation": []}
    for label in labels:
        for candidate in label["candidates"]:
            candidate["accept_votes"] = sum(
                review["verdict"] == "accept" for review in candidate["reviews"]
            )
        eligible = [
            i
            for i, item in enumerate(label["candidates"])
            if item["conversion"]["status"] != "insufficient_context"
        ]
        if not eligible:
            label.update(selected=None, decision="insufficient_context")
            continue
        # При равенстве голосов max выбирает первый вариант.
        best = max(eligible, key=lambda i: label["candidates"][i]["accept_votes"])
        votes = label["candidates"][best]["accept_votes"]
        label["selected"] = best if votes >= settings["min_votes"] else None
        label["decision"] = "accept" if label["selected"] is not None else "reject"
        if label["selected"] is None:
            continue
        conversion = label["candidates"][best]["conversion"]
        label["status"] = conversion["status"]
        messages, stored = training_trace(
            conversion, label["material"], prompts, cfg["output_language"]
        )
        if not stored["ok"]:
            label["decision"] = (
                stored["error"]
                if stored["error"]
                in ("insufficient_context", "unresolved_source_tool_call")
                else "storage_rejected"
            )
            label["error"] = stored["error"]
            continue
        identity = {
            key: label[key]
            for key in ("source", "source_row", "turn", "group", "family", "split")
            if key in label
        }
        # Исходный target сохранён отдельно, а не подмешан во вход student.
        accepted[label["split"]].append(
            {
                **identity,
                "messages": messages,
                "tools": cfg["tools"],
                "status": conversion["status"],
                "source_context": label["material"]["history"],
                "original_target": label["material"]["target"],
            }
        )
    save_rows(output_dir / "labels.jsonl", labels)
    for split, examples in accepted.items():
        save_rows(output_dir / f"{split}.jsonl", examples)
    print(
        "Статусы экспортированных строк:",
        dict(Counter(row["status"] for part in accepted.values() for row in part)),
    )
    print(
        f"Принято train={len(accepted['train'])}, "
        f"validation={len(accepted['validation'])}."
    )

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка function-calling данных.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
