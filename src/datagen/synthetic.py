"""Сборка авторских симуляций с настоящими ответами памяти мира."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from jsonschema import validate
from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.datagen import load_rows, save_rows
from src.engine import init_world, read_world, record_event


def initial_entities(family: dict) -> list[dict]:
    """Разделить общую сцену и служебное знание рассказчика."""
    entities = [
        {
            "id": "scene",
            "description": family["scene_description"],
            "state": {"kind": "scene"},
            "known_by": ["player", "npc"],
        },
        {
            "id": "player",
            "description": family["player_description"],
            "state": {"kind": "character", "scene_id": "scene"},
            "known_by": ["player", "npc"],
        },
        {
            "id": "npc",
            "description": family["npc_description"],
            "state": {"kind": "character", "scene_id": "scene"},
            "known_by": ["player", "npc"],
        },
    ]
    if family.get("private_context"):
        entities.append(
            {
                "id": "director_notes",
                "description": family["private_context"],
                "state": {"kind": "note", "scene_id": "scene"},
                "known_by": [],
            }
        )
    for entity in deepcopy(family["entities"]):
        entity["state"].setdefault("scene_id", "scene")
        entities.append(entity)
    if len({entity["id"] for entity in entities}) != len(entities):
        raise ValueError(f"Duplicate initial entity in {family['id']}")
    return entities


def build_episode(family: dict, variant: dict, index: int, cfg: dict) -> dict:
    """Исполнить один независимый ход; успешные ответы не сочиняются."""
    identity = f"{family['id']}:{index:02d}"
    entities = initial_entities(family)
    # Вызов должен брать идентификаторы из мира, а не запоминать константы SFT.
    source_ids = {entity["id"] for entity in entities} | {
        change["entity_id"]
        for candidate in family["variants"]
        for event in candidate["events"]
        for change in event["changes"]
    }
    aliases = {source: f"{source}_{family['id']}" for source in source_ids}

    def remap(value):
        if isinstance(value, dict):
            return {
                key: item if key == "kind" else remap(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [remap(item) for item in value]
        return aliases.get(value, value) if isinstance(value, str) else value

    entities, variant = remap(entities), remap(variant)
    scene, actor = aliases["scene"], aliases["player"]
    query = f"{scene} {actor}"
    definitions = {
        tool["function"]["name"]: tool["function"]["parameters"]
        for tool in cfg["tools"]
    }
    with TemporaryDirectory(prefix="story-teller-simulation-") as temporary:
        database = Path(temporary) / "world.sqlite"
        init_world(database, entities)
        world_before = read_world(database, query, "world", 12, 6000)
        actor_before = read_world(database, query, actor, 12, 6000)
        evidence = {
            "mode": "player_turn",
            "output_language": cfg["output_language"],
            "scene_id": scene,
            "actor_id": actor,
            "player_action": variant["action"],
            "event_trigger": None,
            "context": world_before,
        }
        messages = [
            {"role": "system", "content": cfg["prompts"]["world_step"]},
            {"role": "user", "content": json.dumps({"evidence": evidence})},
        ]
        trace, committed = [], []

        def append_call(name: str, arguments: dict) -> dict:
            validate(arguments, definitions[name])
            call_id = f"{identity}_{len(trace)}_0"
            result = (
                read_world(database, **arguments, max_records=12, max_chars=6000)
                if name == "read_world"
                else record_event(database, call_id=call_id, **arguments)
            )
            if not result["ok"]:
                raise ValueError(f"{identity}: {name}: {result}")
            call = {"name": name, "arguments": arguments}
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": call_id, "type": "function", "function": call}
                        ],
                    },
                    {
                        "role": "tool",
                        "name": name,
                        "tool_call_id": call_id,
                        "content": json.dumps({"evidence": result}),
                    },
                ]
            )
            trace.append({"call_id": call_id, "call": call, "result": result})
            return result

        current = append_call(
            "read_world",
            {
                "query": query,
                "perspective": variant["read_perspective"],
            },
        )["world_version"]
        for event in variant["events"]:
            arguments = {"base_version": current, "scene_id": scene, **event}
            result = append_call("record_event", arguments)
            current = result["world_version"]
            committed.append(
                {"call_id": trace[-1]["call_id"], **arguments, "result": result}
            )
        messages.append({"role": "assistant", "content": '{"calls":[]}'})
        actor_after = read_world(database, query, actor, 12, 6000)
        world_after = read_world(database, query, "world", 12, 6000)
        if any(
            entity["id"] == aliases.get("director_notes")
            for entity in actor_after["entities"]
        ):
            raise ValueError(f"Director-only entity leaked in {identity}")
    narration_evidence = {
        "output_language": cfg["output_language"],
        "context_before": actor_before,
        "context_after": actor_after,
        "player_action": variant["action"],
        "committed_events": [e for e in committed if actor in e["known_by"]],
    }
    narration_messages = [
        {"role": "system", "content": cfg["prompts"]["narration"]},
        {"role": "user", "content": json.dumps({"evidence": narration_evidence})},
        {"role": "assistant", "content": variant["narration"]},
    ]
    return {
        "id": identity,
        "group": family["id"],
        "family": family["theme"],
        "source": "authored_agent_simulation",
        "messages": messages,
        "tools": cfg["tools"],
        "narration_messages": narration_messages,
        "simulation": {
            "source_id_aliases": aliases,
            "initial_entities": entities,
            "player_action": variant["action"],
            "trace": trace,
            "actor_after": actor_after,
            "world_after": world_after,
        },
    }


def run(settings: dict) -> Path:
    """Разделить семьи до сборки вариантов и сохранить воспроизводимые трассы."""
    cfg = load_config(ROOT / settings["project"])
    output = ROOT / settings["output"]
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty output: {output}")
    families = [
        family
        for path in sorted((ROOT / settings["authored"]).glob("*.jsonl"))
        for family in load_rows(path)
    ]
    if len(families) != 100 or len({f["id"] for f in families}) != 100:
        raise ValueError("Expected exactly 100 different scenario families")
    if any(len(family["variants"]) != 5 for family in families):
        raise ValueError("Each family must contain five authored variants")
    indices = list(range(len(families)))
    Random(settings["seed"]).shuffle(indices)
    validation_ids = {families[i]["id"] for i in indices[:20]}
    rows = {"train": [], "validation": []}
    for family in families:
        split = "validation" if family["id"] in validation_ids else "train"
        actions = [variant["action"] for variant in family["variants"]]
        if len(set(actions)) != 5:
            raise ValueError(f"Repeated player action in {family['id']}")
        for index, variant in enumerate(family["variants"], 1):
            episode = build_episode(family, variant, index, cfg)
            episode["split"] = split
            rows[split].append(episode)
    assert len(rows["train"]) == 400 and len(rows["validation"]) == 100
    assert not (
        {row["group"] for row in rows["train"]}
        & {row["group"] for row in rows["validation"]}
    )
    output.mkdir(parents=True, exist_ok=True)
    for split, examples in rows.items():
        save_rows(output / f"{split}.jsonl", examples)
    metadata = {
        "source": "Codex-authored scenario families; real SQLite tool execution",
        "independent_scenario_families": 100,
        "variants_per_family": 5,
        "train": 400,
        "validation": 100,
        "train_groups": 80,
        "validation_groups": 20,
        "split_unit": "scenario_family",
        "seed": settings["seed"],
        "tools": dict(
            Counter(
                step["call"]["name"]
                for part in rows.values()
                for row in part
                for step in row["simulation"]["trace"]
            )
        ),
        "training_target": "tool decisions followed by explicit STOP",
        "narration": "separate actor-only messages; excluded from FC-only SFT",
        "limitations": [
            "Synthetic authored continuations, not 500 independent model rollouts.",
            "Five related variants per family; split families never overlap.",
            "Storage replay verifies API behavior, not semantic plausibility.",
            "No independent semantic judge has certified all examples.",
        ],
    }
    (output / "selection.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    OmegaConf.save(
        OmegaConf.create({"synthetic": settings, "project": cfg}),
        output / "settings.yaml",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/synthetic_agent.yaml"
    )
    args = parser.parse_args()
    print(run(load_config(args.config)))


if __name__ == "__main__":
    main()
