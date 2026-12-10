import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.engine import init_world, read_world
from src.evaluation.world_generation import messages_for
from src.inference import adapter_request, generate_batch, load_llm
from src.runner import execute_call, parse_calls


def run_turns(llm, cfg: dict, jobs: list[tuple[Path, dict, str]]) -> list[dict]:
    """Генерировать один раунд всех активных сцен до зависимых вызовов."""
    model, limits = cfg["model"], cfg["evaluation"]
    if model.get("tools_in_system"):
        raise ValueError("Batched FC supports native tools only")
    lora = adapter_request(model)
    states = []
    for path, turn, turn_id in jobs:
        mode = turn.get("mode", "player_turn")
        if mode not in {"player_turn", "background"}:
            raise ValueError("Mode must be player_turn or background")
        turn = {**turn, "mode": mode}
        query = f"{turn['scene_id']} {turn['actor_id']}"
        initial = read_world(
            path, query, "world", limits["max_records"], limits["max_chars"]
        )
        actor = read_world(
            path, query, turn["actor_id"], limits["max_records"], limits["max_chars"]
        )
        evidence = {
            "mode": mode,
            "output_language": cfg["output_language"],
            "scene_id": turn["scene_id"],
            "actor_id": turn["actor_id"],
            "player_action": turn["player_action"],
            "event_trigger": turn.get("event_trigger"),
            "context": initial,
        }
        for key in ("world_rules", "setting"):
            if key in turn:
                evidence[key] = turn[key]
        states.append(
            {
                "path": path,
                "turn": turn,
                "query": query,
                "messages": [
                    {"role": "system", "content": cfg["prompts"]["world_step"]},
                    {"role": "user", "content": json.dumps({"evidence": evidence})},
                ],
                "result": {
                    "turn_id": turn_id,
                    "mode": mode,
                    "initial_context": initial,
                    "actor_context_before": actor,
                    "trace": [],
                    "committed_events": [],
                    "narration": None,
                    "narration_context": None,
                    "stop_reason": "step_limit",
                    "technical": {
                        "format_errors": 0,
                        "tool_errors": 0,
                        "read_calls": 0,
                        "commits": 0,
                    },
                },
            }
        )
    for round_index in range(limits["max_steps"]):
        active = [
            state for state in states if state["result"]["stop_reason"] != "complete"
        ]
        if not active:
            break
        generated = generate_batch(
            llm,
            [state["messages"] for state in active],
            model["sampling"],
            tools=cfg["tools"],
            template_kwargs=model["template_kwargs"],
            lora_request=lora,
        )
        if len(generated) != len(active) or any(len(item) != 1 for item in generated):
            raise ValueError(
                "Expected exactly one tool-decision output per active case"
            )
        for state, candidates in zip(active, generated, strict=True):
            raw = candidates[0]
            result = state["result"]
            try:
                calls = parse_calls(raw)
                if len(calls) > 1:
                    raise ValueError("Choose one next call and wait for its result")
            except (ValueError, SyntaxError, TypeError, KeyError) as error:
                result["technical"]["format_errors"] += 1
                response = {
                    "ok": False,
                    "error": "invalid_call_format",
                    "detail": str(error),
                }
                result["trace"].append(
                    {"round": round_index, "raw": raw, "result": response}
                )
                state["messages"].extend(
                    [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": json.dumps({"evidence": response})},
                    ]
                )
                continue
            if not calls:
                result["trace"].append({"round": round_index, "raw": raw, "calls": []})
                result["stop_reason"] = "complete"
                continue
            call = calls[0]
            call_id = f"{result['turn_id']}_{round_index}_0"
            response = execute_call(state["path"], call, state["turn"], call_id, cfg)
            result["trace"].append(
                {
                    "round": round_index,
                    "raw": raw,
                    "call_id": call_id,
                    "call": call,
                    "result": response,
                }
            )
            result["technical"]["tool_errors"] += not response["ok"]
            result["technical"]["read_calls"] += call["name"] == "read_world"
            if call["name"] == "record_event" and response["ok"]:
                result["committed_events"].append(
                    {"call_id": call_id, **call["arguments"], "result": response}
                )
                result["technical"]["commits"] += 1
            state["messages"].extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "id": call_id, "function": call}
                        ],
                    },
                    {
                        "role": "tool",
                        "name": call["name"],
                        "tool_call_id": call_id,
                        "content": json.dumps({"evidence": response}),
                    },
                ]
            )
    narrators, conversations = [], []
    for state in states:
        result, turn = state["result"], state["turn"]
        result["rounds"] = len(result["trace"])
        if result["stop_reason"] != "complete" or result["mode"] != "player_turn":
            continue
        visible = read_world(
            state["path"],
            state["query"],
            turn["actor_id"],
            limits["max_records"],
            limits["max_chars"],
        )
        context = {
            "output_language": cfg["output_language"],
            "context_before": result["actor_context_before"],
            "context_after": visible,
            "player_action": turn["player_action"],
            "committed_events": [
                event
                for event in result["committed_events"]
                if turn["actor_id"] in event["known_by"]
            ],
        }
        result["narration_context"] = context
        narrators.append(state)
        conversations.append(
            [
                {"role": "system", "content": cfg["prompts"]["narration"]},
                {"role": "user", "content": json.dumps({"evidence": context})},
            ]
        )
    if narrators:
        sampling = {**model["sampling"], "max_tokens": limits["narration_tokens"]}
        generated = generate_batch(
            llm,
            conversations,
            sampling,
            template_kwargs=model["template_kwargs"],
            lora_request=lora,
        )
        if len(generated) != len(narrators) or any(
            len(item) != 1 for item in generated
        ):
            raise ValueError("Expected exactly one narration per completed player case")
        for state, candidates in zip(narrators, generated, strict=True):
            state["result"]["narration"] = candidates[0]
    return [state["result"] for state in states]


def run(cfg: dict, llm=None) -> Path:
    """Сохранить тот же формат FC-эксперимента, выполняя независимые сцены пачками."""
    evaluation, model = cfg["evaluation"], cfg["model"]
    if model.get("tools_in_system"):
        raise ValueError("Batched FC supports native tools only")
    cases = load_config(ROOT / evaluation["scenarios"])["cases"]
    setting = load_config(ROOT / evaluation["setting"])
    common = {
        "world_rules": setting["rules"],
        "setting": {key: setting[key] for key in ("name", "premise", "tone")},
    }
    directory = (
        ROOT / evaluation["output"] / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(
        OmegaConf.create({**cfg, "execution": {"mode": "round_batch"}}),
        directory / "settings.yaml",
    )
    if llm is None:
        llm = load_llm({"model": model["id"], **model["engine"]})
    totals = {
        "turns": 0,
        "format_errors": 0,
        "tool_errors": 0,
        "read_calls": 0,
        "commits": 0,
        "step_limits": 0,
        "context_limits": 0,
    }
    with (directory / "records.jsonl").open("w", encoding="utf-8") as output:
        for seed in evaluation["seeds"]:
            jobs, prepared = [], []
            for index, case in enumerate(cases):
                case = {**common, **case}
                path = directory / f"world_{index}_{seed}.sqlite"
                init_world(path, case["initial_entities"])
                prepared.append(case)
                jobs.append((path, case, f"{case['id']}_{seed}"))
            settings = {
                **cfg,
                "model": {**model, "sampling": {**model["sampling"], "seed": seed}},
            }
            results = run_turns(llm, settings, jobs)
            for (path, _, _), case, result in zip(jobs, prepared, results, strict=True):
                row = {
                    "case_id": case["id"],
                    "seed": seed,
                    "input": case,
                    "database": path.name,
                    **result,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                totals["turns"] += 1
                totals["step_limits"] += result["stop_reason"] == "step_limit"
                totals["context_limits"] += result["stop_reason"] == "context_limit"
                for key, value in result["technical"].items():
                    totals[key] += value
                print(f"{case['id']} seed={seed}: {result['technical']}", flush=True)
    (directory / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(directory)
    return directory


def run_world(cfg: dict, llm=None) -> Path:
    """Генерировать все независимые текстовые задания одного seed одной пачкой."""
    settings, model = cfg["world_generation"], cfg["model"]
    suite = load_config(ROOT / settings["scenarios"])
    setting = load_config(ROOT / suite["setting"])
    cases = suite["cases"]
    directory = (
        ROOT
        / settings["output"]
        / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    )
    directory.mkdir(parents=True, exist_ok=False)
    snapshot = {
        **cfg,
        "world_generation_snapshot": {"scenarios": suite, "setting": setting},
        "execution": {"mode": "case_batch", "timing_scope": "batch"},
    }
    OmegaConf.save(OmegaConf.create(snapshot), directory / "settings.yaml")
    if llm is None:
        llm = load_llm({"model": model["id"], **model["engine"]})
    lora = adapter_request(model)
    count = 0
    with (directory / "records.jsonl").open("w", encoding="utf-8") as output:
        for seed in settings["seeds"]:
            sampling = {
                **model["sampling"],
                "n": 1,
                "seed": seed,
                "max_tokens": settings["max_tokens"],
            }
            messages = [
                messages_for(setting, case, cfg["output_language"]) for case in cases
            ]
            started = perf_counter()
            generated = generate_batch(
                llm,
                messages,
                sampling,
                tools=None,
                template_kwargs=model.get("template_kwargs", {}),
                lora_request=lora,
            )
            elapsed = perf_counter() - started
            if len(generated) != len(cases) or any(
                len(item) != 1 for item in generated
            ):
                raise ValueError("Expected exactly one prose output per case")
            for case, conversation, candidates in zip(
                cases, messages, generated, strict=True
            ):
                record = {
                    "case_id": case["id"],
                    "seed": seed,
                    "input": {"messages": conversation},
                    "rubric": case["rubric"],
                    "raw_text": candidates[0],
                    "elapsed_seconds": elapsed,
                    "timing_scope": "batch",
                    "batch_size": len(cases),
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                count += 1
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "records": count,
                "cases": len(cases),
                "seeds": len(settings["seeds"]),
                "timing_scope": "batch",
            },
            indent=2,
        )
        + "\n"
    )
    print(directory)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    arguments = parser.parse_args()
    run(load_config(arguments.config))


if __name__ == "__main__":
    main()
