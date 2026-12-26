import argparse
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.evaluation import batched
from src.inference import load_llm


def run(config_path: Path, group_index: int) -> None:
    plan = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    base = load_config(ROOT / plan["base_config"])
    engine = {**base["model"]["engine"], **plan["engine"]}
    seeds = plan["seed_groups"][group_index]
    llm = load_llm({"model": base["model"]["id"], **engine})

    for variant in plan["variants"]:
        cfg = deepcopy(base)
        cfg["model"]["type"] = plan["model_type"]
        cfg["model"]["engine"] = engine
        if "lora_path" in variant:
            cfg["model"]["lora_path"] = variant["lora_path"]
            cfg["model"]["lora_id"] = variant["lora_id"]
        cfg["evaluation"]["seeds"] = seeds
        cfg["world_generation"]["seeds"] = seeds
        directory = f"{plan['output']}/{variant['name']}/group_{group_index}"
        cfg["evaluation"]["output"] = f"{directory}/function_calling"
        cfg["world_generation"]["output"] = f"{directory}/world_generation"
        print(f"{variant['name']}: seeds={seeds}", flush=True)
        batched.run(cfg, llm)
        batched.run_world(cfg, llm)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--group", type=int, default=0)
    arguments = parser.parse_args()
    run(arguments.config, arguments.group)


if __name__ == "__main__":
    main()
