import argparse
import json
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.engine import init_world
from src.inference import load_llm
from src.runner import run_turn


def run(cfg: dict, llm=None) -> Path:
    evaluation, model = cfg["evaluation"], cfg["model"]
    cases = OmegaConf.to_container(OmegaConf.load(evaluation["scenarios"]))["cases"]
    setting = OmegaConf.to_container(OmegaConf.load(evaluation["setting"]))
    common = {"world_rules": setting["rules"], "setting": {
        key: setting[key] for key in ("name", "premise", "tone")}}
    directory = Path(evaluation["output"]) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.create(cfg), directory / "settings.yaml")
    if llm is None:
        llm = load_llm({"model": model["id"], **model["engine"]})
    totals = {"turns": 0, "format_errors": 0, "tool_errors": 0,
              "read_calls": 0, "commits": 0, "step_limits": 0,
              "context_limits": 0}
    with (directory / "records.jsonl").open("w") as output:
        for seed in evaluation["seeds"]:
            for index, case in enumerate(cases):
                case = {**common, **case}
                path = directory / f"world_{index}_{seed}.sqlite"
                init_world(path, case["initial_entities"])
                settings = {**cfg, "model": {**model, "sampling": {
                    **model["sampling"], "seed": seed}}}
                result = run_turn(llm, settings, path, case, f"{case['id']}_{seed}")
                row = {"case_id": case["id"], "seed": seed, "input": case,
                       "database": path.name, **result}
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run independent world-memory scenarios.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
