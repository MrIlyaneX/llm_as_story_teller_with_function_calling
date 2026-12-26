import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.inference import adapter_request, generate_batch, load_llm


def messages_for(setting: dict, case: dict, language: str) -> list[dict]:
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


def run(cfg: dict, llm=None) -> Path:
    settings, model = cfg["world_generation"], cfg["model"]
    suite = OmegaConf.to_container(
        OmegaConf.load(ROOT / settings["scenarios"]),
        resolve=True,
    )
    setting = OmegaConf.to_container(
        OmegaConf.load(ROOT / suite["setting"]),
        resolve=True,
    )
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
            for case in cases:
                messages = messages_for(setting, case, cfg["output_language"])
                started = perf_counter()
                generated = generate_batch(
                    llm,
                    [messages],
                    sampling,
                    tools=None,
                    template_kwargs=model.get("template_kwargs", {}),
                    lora_request=lora,
                )
                elapsed = perf_counter() - started
                if len(generated) != 1 or len(generated[0]) != 1:
                    raise ValueError("Expected exactly one prose output per case")
                record = {
                    "case_id": case["id"],
                    "seed": seed,
                    "input": {"messages": messages},
                    "rubric": case["rubric"],
                    "raw_text": generated[0][0],
                    "elapsed_seconds": elapsed,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                count += 1
                print(f"world generation: {case['id']} seed={seed}", flush=True)
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "records": count,
                "cases": len(cases),
                "seeds": len(settings["seeds"]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(directory)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
