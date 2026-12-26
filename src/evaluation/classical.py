import argparse
import json
import math
import re
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.datagen import load_rows
from src.engine import init_world, read_world, record_event

IDENTITY = "classical_tfidf"
CHARACTERS = {"character", "actor", "npc", "player"}


def terms(text: str, ngram_range: list[int]) -> list[str]:
    """Получить словные n-граммы без обучения на запросе или целевом ответе."""
    words = re.findall(r"\w+(?:'\w+)?", text.casefold())
    return [
        " ".join(words[start : start + size])
        for size in range(ngram_range[0], ngram_range[1] + 1)
        for start in range(len(words) - size + 1)
    ]


def context_text(context: dict) -> str:
    """Использовать только входные описания и состояние, исключая технические ID."""
    entities = context.get("entities", [])
    aliases = {
        entity["id"]: entity.get("state", {}).get("kind", "entity")
        for entity in entities
    }
    parts = []
    for entity in entities:
        state = {
            key: value
            for key, value in entity.get("state", {}).items()
            if key not in {"scene_id", "location"}
        }
        text = entity.get("description", "") + " " + json.dumps(state, sort_keys=True)
        for identity, kind in aliases.items():
            text = text.replace(identity, kind)
        parts.append(text)
    parts.extend(event["text"] for event in context.get("events", []))
    return "\n".join(parts)


def initial_evidence(row: dict) -> dict:
    """Прочитать первый вход до целевых вызовов и результатов инструментов."""
    message = next(message for message in row["messages"] if message["role"] == "user")
    return json.loads(message["content"])["evidence"]


class TfidfRetriever:
    """TF-IDF с гладким IDF, логарифмическим TF и косинусным сходством.

    Веса слов вычисляются только по входам обучающей выборки. Контекст и действие
    сравниваются отдельно, затем их сходства усредняются с весами из YAML.
    При равенстве выигрывает более ранняя строка обучающего файла.
    """

    def __init__(self, rows: list[dict], settings: dict) -> None:
        if not rows or any(row.get("split") != "train" for row in rows):
            raise ValueError("Fit requires nonempty training rows only")
        self.rows = deepcopy(rows)
        self.settings = settings
        self.inputs = [initial_evidence(row) for row in rows]
        pairs = [
            (context_text(item["context"]), item["player_action"] or "")
            for item in self.inputs
        ]
        frequency = Counter()
        for context, action in pairs:
            frequency.update(
                set(terms(context, settings["ngram_range"]))
                | set(terms(action, settings["ngram_range"]))
            )
        count = len(rows)
        self.idf = {
            term: math.log((1 + count) / (1 + found)) + 1
            for term, found in frequency.items()
        }
        self.vectors = [
            (self.vector(context), self.vector(action)) for context, action in pairs
        ]

    def vector(self, text: str) -> dict[str, float]:
        """Нормировать TF-IDF; незнакомые слова не меняют обученный словарь."""
        counts = Counter(terms(text, self.settings["ngram_range"]))
        vector = {
            term: (1 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        return {term: weight / norm for term, weight in vector.items()} if norm else {}

    def similarity(self, left: str, right: str) -> float:
        """Сравнить тексты в словаре, уже обученном на train."""
        first, second = self.vector(left), self.vector(right)
        return sum(weight * second.get(term, 0) for term, weight in first.items())

    def retrieve(self, context: str, action: str) -> tuple[dict, dict]:
        query = self.vector(context), self.vector(action)
        weights = self.settings["context_weight"], self.settings["action_weight"]
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Retrieval weights must be nonnegative and sum to >0")
        scores = [
            sum(
                weight
                * sum(value * target.get(term, 0) for term, value in source.items())
                for weight, source, target in zip(weights, query, pair, strict=True)
            )
            / sum(weights)
            for pair in self.vectors
        ]
        index = max(range(len(scores)), key=scores.__getitem__)
        row = self.rows[index]
        return row, {
            "train_row": index,
            "train_id": row.get("id"),
            "train_group": row.get("group"),
            "cosine_similarity": scores[index],
        }


def translate(value, mapping: dict[str, str]):
    """Заменить только известные ID в скалярных значениях и тексте."""
    if isinstance(value, dict):
        return {key: translate(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [translate(item, mapping) for item in value]
    if isinstance(value, str):
        if value in mapping:
            return mapping[value]
        for old in sorted(mapping, key=len, reverse=True):
            value = re.sub(
                r"(?<!\w)" + re.escape(old) + r"(?!\w)", lambda _: mapping[old], value
            )
    return value


def entity_mapping(
    retriever: TfidfRetriever, source: dict, target: dict, context: dict
) -> dict[str, str]:
    """Перенести роли actor/scene, остальные сущности сопоставить по виду и тексту."""
    mapping = {
        source["actor_id"]: target["actor_id"],
        source["scene_id"]: target["scene_id"],
    }
    used = set(mapping.values())
    for entity in source["context"].get("entities", []):
        if entity["id"] in mapping:
            continue
        kind = entity.get("state", {}).get("kind")
        candidates = [
            candidate
            for candidate in context.get("entities", [])
            if candidate["id"] not in used
            and candidate.get("state", {}).get("kind") == kind
        ]
        scores = [
            (
                retriever.similarity(
                    entity.get("description", ""), candidate.get("description", "")
                ),
                candidate,
            )
            for candidate in candidates
        ]
        if not scores:
            continue
        score, candidate = max(scores, key=lambda pair: pair[0])
        if score > retriever.settings["entity_min_similarity"]:
            mapping[entity["id"]] = candidate["id"]
            used.add(candidate["id"])
    return mapping


def source_events(row: dict) -> list[dict]:
    events = []
    for message in row["messages"]:
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if function["name"] == "record_event":
                arguments = function["arguments"]
                events.append(
                    json.loads(arguments)
                    if isinstance(arguments, str)
                    else deepcopy(arguments)
                )
    return events


def adapt_event(
    event: dict,
    mapping: dict[str, str],
    target: dict,
    context: dict,
    turn_id: str,
    source_ids: set[str],
) -> tuple[dict, dict]:
    """Перенести ID; не подставлять неизвестную аудиторию или неизвестные updates."""
    existing = {entity["id"] for entity in context["entities"]}
    characters = {
        entity["id"]
        for entity in context["entities"]
        if entity.get("state", {}).get("kind") in CHARACTERS
    }
    changes, skipped = [], []
    # Сначала именуем все создания: поля могут ссылаться на соседнее создание.
    for index, change in enumerate(event["changes"]):
        identity = change["entity_id"]
        if change["operation"] == "create":
            stem = re.sub(r"\W+", "_", f"tfidf_{turn_id}_{index}")
            proposed, suffix = stem, 1
            while proposed in existing:
                proposed = f"{stem}_{suffix}"
                suffix += 1
            mapping[identity] = proposed
            existing.add(proposed)
    for change in event["changes"]:
        identity = change["entity_id"]
        if identity not in mapping:
            skipped.append(identity)
            continue
        values = json.dumps(change["state"])
        if any(f'"{unknown}"' in values for unknown in source_ids - mapping.keys()):
            skipped.append(identity)
            continue
        changes.append(translate(change, mapping))
        if (
            change["operation"] == "create"
            and change["state"].get("kind") in CHARACTERS
        ):
            characters.add(mapping[identity])
    audience = list(
        dict.fromkeys(
            mapping[actor]
            for actor in event["known_by"]
            if actor in mapping and mapping[actor] in characters
        )
    )
    arguments = {
        "base_version": context["world_version"],
        "scene_id": target["scene_id"],
        "text": translate(event["text"], mapping),
        "known_by": audience,
        "changes": changes,
    }
    return arguments, {
        "skipped_update_ids": skipped,
        "dropped_audience_ids": [
            actor
            for actor in event["known_by"]
            if actor not in mapping or mapping[actor] not in characters
        ],
    }


def run_turn(
    retriever: TfidfRetriever, cfg: dict, path: Path, case: dict, turn_id: str
) -> dict:
    """Один найденный пример предлагает продолжение; SQLite подтверждает лишь запись."""
    limits = cfg["evaluation"]
    query = f"{case['scene_id']} {case['actor_id']}"
    initial = read_world(
        path, query, "world", limits["max_records"], limits["max_chars"]
    )
    actor_before = read_world(
        path, query, case["actor_id"], limits["max_records"], limits["max_chars"]
    )
    read_args = {"query": query, "perspective": "world"}
    current = read_world(
        path,
        **read_args,
        max_records=limits["max_records"],
        max_chars=limits["max_chars"],
    )
    read_call = {"name": "read_world", "arguments": read_args}
    trace = [
        {
            "round": 0,
            "raw": json.dumps({"calls": [read_call]}),
            "call_id": f"{turn_id}_0_0",
            "call": read_call,
            "result": current,
        }
    ]
    row, retrieval = retriever.retrieve(context_text(current), case["player_action"])
    source = initial_evidence(row)
    source_ids = {entity["id"] for entity in source["context"].get("entities", [])}
    mapping = entity_mapping(retriever, source, case, current)
    committed, adaptations = [], []
    errors = 0
    for index, event in enumerate(source_events(row), start=1):
        arguments, adaptation = adapt_event(
            event, mapping, case, current, turn_id, source_ids
        )
        adaptations.append(adaptation)
        call = {"name": "record_event", "arguments": arguments}
        call_id = f"{turn_id}_{index}_0"
        result = record_event(path, call_id=call_id, **arguments)
        trace.append(
            {
                "round": index,
                "raw": json.dumps({"calls": [call]}),
                "call_id": call_id,
                "call": call,
                "result": result,
            }
        )
        errors += not result["ok"]
        if result["ok"]:
            committed.append({"call_id": call_id, **arguments, "result": result})
        current = read_world(
            path, query, "world", limits["max_records"], limits["max_chars"]
        )
    trace.append({"round": len(trace), "raw": '{"calls":[]}', "calls": []})
    visible = read_world(
        path, query, case["actor_id"], limits["max_records"], limits["max_chars"]
    )
    narrative = row.get("narration_messages", [])
    narration = (
        translate(narrative[-1]["content"], mapping) if narrative and not errors else ""
    )
    narration_context = {
        "output_language": cfg["output_language"],
        "context_before": actor_before,
        "context_after": visible,
        "player_action": case["player_action"],
        "committed_events": [
            event for event in committed if case["actor_id"] in event["known_by"]
        ],
    }
    return {
        "turn_id": turn_id,
        "mode": case.get("mode", "player_turn"),
        "initial_context": initial,
        "actor_context_before": actor_before,
        "trace": trace,
        "committed_events": committed,
        "narration": narration,
        "narration_context": narration_context,
        "stop_reason": "complete",
        "rounds": len(trace),
        "technical": {
            "format_errors": 0,
            "tool_errors": errors,
            "read_calls": 1,
            "commits": len(committed),
        },
        "retrieval": {
            **retrieval,
            "entity_mapping": mapping,
            "adaptations": adaptations,
        },
    }


def save_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def world_messages(setting: dict, case: dict, language: str) -> list[dict]:
    """Сохранить тот же запрос текстового benchmark без импорта GPU-инференса."""
    rules = "\n".join(f"- {rule}" for rule in setting["rules"])
    system = (
        "You narrate a single-player text game and develop its living world.\n"
        f"Write in {language}, aiming for 150-220 words. Use ordinary prose only: "
        "no JSON, tool calls, analysis or commentary about the task.\n"
        "Create compatible concrete details as needed. The player retains their "
        "character's next voluntary decisions. A party, levels, conflict and "
        "power progression are optional. No successful outcome is required.\n\n"
        f"Setting: {setting['name']}\n{setting['premise']}\n"
        f"Tone: {setting['tone']}\nWorld principles:\n{rules}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": case["input"]},
    ]


def run(settings: dict) -> Path:
    """Обучить индекс только на train и отдельно сохранить FC и текстовый benchmark."""
    cfg = load_config(ROOT / settings["project"])
    rows = load_rows(ROOT / settings["train"])
    if len(rows) != settings["expected_train_dialogues"]:
        raise ValueError("Unexpected number of training dialogues")
    started = perf_counter()
    retriever = TfidfRetriever(rows, settings["vectorizer"])
    fit_seconds = perf_counter() - started
    directory = (
        ROOT
        / settings["output"]
        / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    )
    directory.mkdir(parents=True, exist_ok=False)
    model = {
        "id": IDENTITY,
        "type": "classical",
        "engine": {},
        "sampling": {"seed": settings["seed"]},
    }
    snapshot = {
        **cfg,
        "model": model,
        "classical": {
            **settings,
            "train_dialogues": len(rows),
            "fit_seconds": fit_seconds,
            "deterministic": True,
            "independent_repeats": 1,
        },
    }
    seed = settings["seed"]
    suite = load_config(ROOT / cfg["evaluation"]["scenarios"])
    setting = load_config(ROOT / cfg["evaluation"]["setting"])
    fc = directory / "fc"
    fc.mkdir()
    fc_snapshot = {
        **snapshot,
        "evaluation": {**cfg["evaluation"], "seeds": [seed], "output": str(fc)},
        "evaluation_snapshot": {"scenarios": suite, "setting": setting},
    }
    OmegaConf.save(OmegaConf.create(fc_snapshot), fc / "settings.yaml")
    totals = {
        "turns": 0,
        "format_errors": 0,
        "tool_errors": 0,
        "read_calls": 0,
        "commits": 0,
        "step_limits": 0,
        "context_limits": 0,
    }
    with (fc / "records.jsonl").open("w", encoding="utf-8") as output:
        for index, case in enumerate(suite["cases"]):
            case = {
                "world_rules": setting["rules"],
                "setting": {key: setting[key] for key in ("name", "premise", "tone")},
                **case,
            }
            path = fc / f"world_{index}_{seed}.sqlite"
            init_world(path, case["initial_entities"])
            result = run_turn(retriever, cfg, path, case, f"{case['id']}_{seed}")
            record = {
                "case_id": case["id"],
                "seed": seed,
                "input": case,
                "database": path.name,
                **result,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            totals["turns"] += 1
            for key, value in result["technical"].items():
                totals[key] += value
    save_json(fc / "summary.json", {**totals, "model": IDENTITY, "deterministic": True})
    world = directory / "world_generation"
    world.mkdir()
    world_suite = load_config(ROOT / cfg["world_generation"]["scenarios"])
    world_setting = load_config(ROOT / world_suite["setting"])
    world_snapshot = {
        **snapshot,
        "world_generation": {
            **cfg["world_generation"],
            "seeds": [seed],
            "output": str(world),
        },
        "world_generation_snapshot": {
            "scenarios": world_suite,
            "setting": world_setting,
        },
    }
    OmegaConf.save(OmegaConf.create(world_snapshot), world / "settings.yaml")
    with (world / "records.jsonl").open("w", encoding="utf-8") as output:
        for case in world_suite["cases"]:
            started = perf_counter()
            row, retrieval = retriever.retrieve(case["input"], case["input"])
            narrative = row.get("narration_messages", [])
            text = narrative[-1]["content"] if narrative else ""
            record = {
                "case_id": case["id"],
                "seed": seed,
                "input": {
                    "messages": world_messages(
                        world_setting, case, cfg["output_language"]
                    )
                },
                "rubric": case["rubric"],
                "raw_text": text,
                "elapsed_seconds": perf_counter() - started,
                "retrieval": retrieval,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    save_json(
        world / "summary.json",
        {
            "records": len(world_suite["cases"]),
            "cases": len(world_suite["cases"]),
            "seeds": 1,
            "model": IDENTITY,
            "deterministic": True,
        },
    )
    OmegaConf.save(OmegaConf.create(snapshot), directory / "settings.yaml")
    save_json(
        directory / "summary.json",
        {
            "model": IDENTITY,
            "train_dialogues": len(rows),
            "fit_seconds": fit_seconds,
            "fc": "fc",
            "world_generation": "world_generation",
            "fc_records": totals["turns"],
            "world_generation_records": len(world_suite["cases"]),
            "deterministic": True,
            "independent_repeats": 1,
        },
    )
    print(directory)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/classical_baseline.yaml"
    )
    arguments = parser.parse_args()
    run(load_config(arguments.config))


if __name__ == "__main__":
    main()
