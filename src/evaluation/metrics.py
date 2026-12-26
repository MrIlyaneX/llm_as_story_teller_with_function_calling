import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from jsonschema import ValidationError, validate
from omegaconf import OmegaConf

from src.engine.store import apply_change, reconstruct

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "tcr_v1"
SEMANTIC_CRITERIA = {
    "fc": (
        "world_consistency",
        "player_agency",
        "perspective",
        "memory_consistency",
        "resolution",
    ),
    "world": ("world_consistency", "player_agency", "perspective", "resolution"),
}


def review_schema(track: str) -> dict:
    """Вернуть схему строки разметки; null означает неопределённость судьи."""
    criterion = {
        "type": "object",
        "additionalProperties": False,
        "required": ["value", "evidence", "reason"],
        "properties": {
            "value": {"type": ["boolean", "null"]},
            "evidence": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "quote"],
                    "properties": {
                        "path": {"type": "string", "pattern": "^/"},
                        "quote": {"type": "string", "minLength": 1},
                    },
                },
            },
            "reason": {"type": "string", "minLength": 1},
        },
    }
    names = SEMANTIC_CRITERIA[track]
    return {
        "type": "object",
        "required": ["schema_version", "track", "case_id", "seed", "review"],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "track": {"const": track},
            "case_id": {"type": "string", "minLength": 1},
            "seed": {"type": "integer"},
            "review": {
                "oneOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["status", "criteria"],
                        "properties": {
                            "status": {"const": "ok"},
                            "criteria": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": list(names),
                                "properties": {name: criterion for name in names},
                            },
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["status", "error"],
                        "properties": {
                            "status": {"const": "judge_error"},
                            "error": {"type": "string", "minLength": 1},
                        },
                    },
                ]
            },
        },
    }


def _pointer(record: dict, pointer: str) -> Any:
    """Разрешить ссылку на данные; смысл цитаты здесь не оценивается."""
    value: Any = record
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def semantic_labels(record: dict | None, row: dict | None, track: str) -> dict:
    """Различать отсутствие, ошибку и неопределённость разметки."""
    names = SEMANTIC_CRITERIA[track]
    result = {"status": "missing", "values": dict.fromkeys(names), "criteria": {}}
    if row is None:
        return result
    try:
        validate(row, review_schema(track))
        if record is None:
            return {**result, "status": "record_missing"}
        if (row["case_id"], row["seed"]) != (record["case_id"], record["seed"]):
            return {**result, "status": "identity_mismatch"}
        if row["review"]["status"] == "judge_error":
            return {**result, "status": "judge_error", "error": row["review"]["error"]}
        criteria = row["review"]["criteria"]
        for criterion in criteria.values():
            for evidence in criterion["evidence"]:
                node = _pointer(record, evidence["path"])
                text = (
                    node
                    if isinstance(node, str)
                    else json.dumps(node, ensure_ascii=False)
                )
                if evidence["quote"] not in text:
                    raise ValueError("Цитата отсутствует в указанном фрагменте")
    except (ValidationError, KeyError, IndexError, TypeError, ValueError) as error:
        return {**result, "status": "invalid", "error": str(error)}
    return {
        "status": "ok",
        "values": {name: criteria[name]["value"] for name in names},
        "criteria": criteria,
    }


def _combined(values: list[bool | None]) -> bool | None:
    if any(value is False for value in values):
        return False
    return None if any(value is None for value in values) else True


def _writes(record: dict) -> tuple[dict | None, list[str]]:
    """Сопоставить подтверждённые записи; одинаковый идемпотентный повтор допустим."""
    trace = record.get("trace")
    commits = record.get("committed_events")
    if not isinstance(trace, list) or not isinstance(commits, list):
        return None, ["write_evidence_missing"]
    traced = {}
    for step in trace:
        call, result = step.get("call", {}), step.get("result", {})
        if call.get("name") == "record_event" and result.get("ok") is True:
            identity = step.get("call_id")
            if not isinstance(identity, str) or not isinstance(
                call.get("arguments"), dict
            ):
                return {}, ["successful_write_incomplete"]
            item = {**call["arguments"], "call_id": identity, "result": result}
            if identity in traced and traced[identity] != item:
                return {}, ["conflicting_trace_replay"]
            traced[identity] = item
    saved = {}
    for item in commits:
        identity = item.get("call_id")
        if not isinstance(identity, str):
            return {}, ["committed_event_incomplete"]
        if identity in saved and saved[identity] != item:
            return {}, ["conflicting_commit_replay"]
        saved[identity] = item
    if traced != saved:
        return {}, ["trace_commit_mismatch"]
    return traced, []


def _database_path(record: dict, directory: Path) -> Path | None:
    value = record.get("database")
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    local = directory / path.name
    if local.is_file():
        return local
    candidate = path if path.is_absolute() else directory / path
    return candidate if candidate.is_file() else None


def _persistence(
    record: dict, directory: Path, writes: dict
) -> tuple[bool | None, list[str]]:
    path = _database_path(record, directory)
    if path is None:
        return None, ["database_missing"]
    initial = record.get("input", {}).get("initial_entities")
    base = record.get("initial_context", {}).get("world_version", 0)
    if base != 0 or not isinstance(initial, list):
        return None, ["fresh_initial_state_unavailable"]
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                return False, ["database_integrity_error"]
            rows = db.execute(
                "SELECT id,call_id,scene_id,text,known_by,changes,request,result "
                "FROM events ORDER BY id"
            ).fetchall()
            expected_rows = {}
            previous_id = 0
            for (
                identity,
                call_id,
                scene,
                text,
                audience,
                changes,
                request,
                response,
            ) in rows:
                request, response = json.loads(request), json.loads(response)
                if (
                    request.get("scene_id") != scene
                    or request.get("text") != text
                    or request.get("known_by") != json.loads(audience)
                    or request.get("changes") != json.loads(changes)
                    or request.get("base_version") != previous_id
                    or response.get("ok") is not True
                    or response.get("event_id") != identity
                    or response.get("world_version") != identity
                ):
                    return False, ["database_journal_inconsistent"]
                expected_rows[call_id] = {
                    **request,
                    "call_id": call_id,
                    "result": response,
                }
                previous_id = identity
            if expected_rows != writes:
                return False, ["database_journal_mismatch"]
            original = {}
            audiences = {}
            for entity in initial:
                state = dict(entity.get("state", {}))
                if "kind" in entity:
                    state["kind"] = entity["kind"]
                original[entity["id"]] = {
                    "id": entity["id"],
                    "description": entity.get("description", ""),
                    "state": state,
                }
                audiences[entity["id"]] = entity.get("known_by", [])
            db_initial = {}
            for identity, description, state, audience in db.execute(
                "SELECT id,description,state,known_by FROM entities "
                "WHERE created_version=0"
            ):
                db_initial[identity] = {
                    "id": identity,
                    "description": description,
                    "state": json.loads(state),
                }
                if audiences.get(identity) != json.loads(audience):
                    return False, ["database_initial_audience_mismatch"]
            if db_initial != original:
                return False, ["database_initial_state_mismatch"]
            expected = original
            created_snapshots = {}
            ordered = sorted(
                writes.values(), key=lambda event: event["result"]["event_id"]
            )
            for event in ordered:
                for change in event["changes"]:
                    apply_change(expected, change)
                created = [
                    change["entity_id"]
                    for change in event["changes"]
                    if change["operation"] == "create"
                ]
                if event["result"].get("created_ids") != created:
                    return False, ["database_created_ids_mismatch"]
                for identity in created:
                    created_snapshots[identity] = {
                        **deepcopy(expected[identity]),
                        "known_by": event["known_by"],
                        "created_version": event["result"]["event_id"],
                    }
            actual_created = {
                identity: {
                    "id": identity,
                    "description": description,
                    "state": json.loads(state),
                    "known_by": json.loads(audience),
                    "created_version": created_version,
                }
                for (
                    identity,
                    description,
                    state,
                    audience,
                    created_version,
                ) in db.execute(
                    "SELECT id,description,state,known_by,created_version "
                    "FROM entities WHERE created_version>0"
                ).fetchall()
            }
            if actual_created != created_snapshots:
                return False, ["database_created_entity_mismatch"]
            actual, _ = reconstruct(db, "world")
            if expected != actual:
                return False, ["database_final_state_mismatch"]
    except (sqlite3.Error, ValueError, KeyError, TypeError) as error:
        return None, ["database_unreadable", str(error)]
    return True, []


def technical_labels(record: dict | None, directory: Path) -> dict:
    """Проверить наблюдаемые условия T, не угадывая смысл рассказа."""
    if record is None:
        return {"value": None, "checks": {}, "flags": ["record_missing"]}
    trace = record.get("trace")
    stop = (
        None
        if not isinstance(trace, list) or not trace
        else (record.get("stop_reason") == "complete" and trace[-1].get("calls") == [])
    )
    if record.get("stop_reason") in {"step_limit", "context_limit"}:
        stop = False
    narration = record.get("narration")
    narration_ok = (
        None
        if "narration" not in record
        else (isinstance(narration, str) and bool(narration.strip()))
    )
    writes, flags = _writes(record)
    trace_ok = None if writes is None else not flags
    persisted, persistence_flags = (
        _persistence(record, directory, writes) if trace_ok else (None, [])
    )
    checks = {
        "explicit_stop": stop,
        "narration_present": narration_ok,
        "trace_commit_agreement": trace_ok,
        "persistence_verified": persisted,
    }
    flags.extend(persistence_flags)
    path = _database_path(record, directory)
    if (
        path
        and Path(record["database"]).is_absolute()
        and path != Path(record["database"])
    ):
        flags.append("database_relocated")
    return {
        "value": _combined(list(checks.values())),
        "checks": checks,
        "flags": flags,
        "database_path": str(path) if path else None,
    }


def score_record(
    record: dict | None, review: dict | None, track: str, directory: Path
) -> dict:
    """Получить бинарный зачёт и отдельные признаки полноты подтверждений."""
    semantic = semantic_labels(record, review, track)
    values = semantic["values"]
    c_names = [name for name in SEMANTIC_CRITERIA[track] if name != "resolution"]
    c_value = _combined([values[name] for name in c_names])
    r_value = values["resolution"]
    technical = technical_labels(record, directory) if track == "fc" else None
    output_present = None
    if track == "world" and record is not None and "raw_text" in record:
        output_present = isinstance(record["raw_text"], str) and bool(
            record["raw_text"].strip()
        )
    passed = c_value is True and r_value is True
    passed = passed and (technical["value"] is True if technical else output_present)
    components = [technical["value"] if technical else output_present, c_value, r_value]
    return {
        "score": int(bool(passed)),
        "T": technical["value"] if technical else None,
        "C": c_value,
        "R": r_value,
        "technical": technical,
        "semantic": semantic,
        "output_present": output_present,
        "record_present": record is not None,
        "semantic_complete": all(value is not None for value in values.values()),
        "score_confirmed": _combined(components) is not None,
    }


def _read_index(path: Path | None) -> dict:
    rows = {}
    if path is None or not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["case_id"], row["seed"])
        if key in rows:
            raise ValueError(f"Повтор case_id/seed в {path}: {key}")
        rows[key] = row
    return rows


def _path(value: str | None, root: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def aggregate(cfg: dict, root: Path = ROOT) -> tuple[list[dict], dict]:
    """Считать по общей запланированной сетке, сохраняя пропуски в знаменателе."""
    details, summaries = [], []
    all_records = {}
    seeds = cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Нужен непустой список уникальных seeds")
    names = [item["name"] for item in cfg["runs"]]
    if len(set(names)) != len(names):
        raise ValueError("Названия вариантов должны быть уникальны")
    for run in cfg["runs"]:
        for track in SEMANTIC_CRITERIA:
            cases = cfg["cases"][track]
            if not cases or len(set(cases)) != len(cases):
                raise ValueError("Нужен непустой список уникальных случаев")
            planned = {(case, seed) for seed in seeds for case in cases}
            records_path = _path(run.get(f"{track}_records"), root)
            reviews_path = _path(run.get(f"{track}_reviews"), root)
            records, reviews = _read_index(records_path), _read_index(reviews_path)
            for key, record in records.items():
                all_records[run["name"], track, *key] = record
            if set(records) - planned or set(reviews) - planned:
                raise ValueError(
                    f"Незапланированные case_id/seed: {run['name']} {track}"
                )
            local_rows = []
            for seed in seeds:
                for case in cases:
                    key = case, seed
                    result = score_record(
                        records.get(key),
                        reviews.get(key),
                        track,
                        records_path.parent if records_path else root,
                    )
                    row = {
                        "run": run["name"],
                        "track": track,
                        "case_id": case,
                        "seed": seed,
                        **result,
                    }
                    details.append(row)
                    local_rows.append(row)
            by_seed = []
            for seed in seeds:
                selected = [row for row in local_rows if row["seed"] == seed]
                by_seed.append(
                    {
                        "seed": seed,
                        "score": mean(row["score"] for row in selected),
                        "planned": len(selected),
                        "confirmed": sum(
                            bool(row["score_confirmed"]) for row in selected
                        ),
                    }
                )
            scores = [row["score"] for row in by_seed]
            total = len(local_rows)
            summaries.append(
                {
                    "run": run["name"],
                    "track": track,
                    "planned": total,
                    "passed": sum(row["score"] for row in local_rows),
                    "score_mean": mean(scores),
                    "score_std": stdev(scores) if len(scores) > 1 else None,
                    "seeds": by_seed,
                    "record_coverage": sum(row["record_present"] for row in local_rows)
                    / total,
                    "semantic_coverage": sum(
                        row["semantic_complete"] for row in local_rows
                    )
                    / total,
                    "score_confirmation_coverage": sum(
                        bool(row["score_confirmed"]) for row in local_rows
                    )
                    / total,
                    "criterion_coverage": {
                        name: sum(
                            row["semantic"]["values"][name] is not None
                            for row in local_rows
                        )
                        / total
                        for name in SEMANTIC_CRITERIA[track]
                    },
                    "review_statuses": dict(
                        Counter(row["semantic"]["status"] for row in local_rows)
                    ),
                    "technical_flags": dict(
                        Counter(
                            flag
                            for row in local_rows
                            for flag in (
                                row["technical"]["flags"] if row["technical"] else []
                            )
                        )
                    ),
                    "preliminary": not all(
                        row["score_confirmed"] for row in local_rows
                    ),
                    "sources": {
                        "records": str(records_path) if records_path else None,
                        "reviews": str(reviews_path) if reviews_path else None,
                    },
                }
            )
    paired = []
    baseline = cfg["baseline"]
    if baseline not in names:
        raise ValueError("Базовый вариант должен присутствовать в runs")
    index = {
        (row["run"], row["track"], row["case_id"], row["seed"]): row for row in details
    }
    for name in names:
        if name == baseline:
            continue
        for track in SEMANTIC_CRITERIA:
            differences, complete = [], 0
            for seed in seeds:
                delta = []
                for case in cfg["cases"][track]:
                    left = all_records.get((name, track, case, seed))
                    right = all_records.get((baseline, track, case, seed))
                    if (
                        left is not None
                        and right is not None
                        and left.get("input") != right.get("input")
                    ):
                        raise ValueError(
                            f"Разные исходные задания: {name}, {case}, {seed}"
                        )
                    a, b = (
                        index[name, track, case, seed],
                        index[baseline, track, case, seed],
                    )
                    delta.append(a["score"] - b["score"])
                    complete += bool(a["score_confirmed"] and b["score_confirmed"])
                differences.append({"seed": seed, "difference": mean(delta)})
            values = [row["difference"] for row in differences]
            planned = len(seeds) * len(cfg["cases"][track])
            paired.append(
                {
                    "run": name,
                    "baseline": baseline,
                    "track": track,
                    "difference_mean": mean(values),
                    "difference_std": stdev(values) if len(values) > 1 else None,
                    "by_seed": differences,
                    "planned_pairs": planned,
                    "confirmed_pair_coverage": complete / planned,
                    "preliminary": complete != planned,
                }
            )
    return details, {
        "schema_version": SCHEMA_VERSION,
        "status": "proposed_uncalibrated",
        "runs": summaries,
        "paired": paired,
    }


def run(config_path: str | Path) -> Path:
    """Сохранить новый расчёт и полный YAML, не меняя исходные ответы и метки."""
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    details, summary = aggregate(cfg)
    directory = (
        ROOT / cfg["output"] / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    )
    directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.create(cfg), directory / "settings.yaml")
    (directory / "scores.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in details),
        encoding="utf-8",
    )
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(directory)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/evaluation_metrics.yaml"
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
