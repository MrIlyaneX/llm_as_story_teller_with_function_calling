import argparse
import json
from datetime import datetime
from pathlib import Path

from jsonschema import ValidationError, validate
from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.inference import generate_batch, load_llm


def judge(cfg: dict) -> Path:
    directory = Path(cfg["evaluation"]["review_run"])
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text()
               .splitlines() if line.strip()]
    conversations = [[
        {"role": "system", "content": cfg["prompts"]["semantic_review"]},
        {"role": "user", "content": json.dumps(
            {"evidence": record}, ensure_ascii=False)},
    ] for record in records]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    review_directory = directory / "reviews" / stamp
    review_directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.create(cfg), review_directory / "settings.yaml")
    model = cfg["qwen"]
    llm = load_llm(model["engine"])
    answers = generate_batch(llm, conversations, model["sampling"],
                             template_kwargs=model["template_kwargs"],
                             schema=cfg["schemas"]["semantic_review"])
    output = review_directory / "reviews.jsonl"
    with output.open("w") as file:
        for record, messages, candidates in zip(records, conversations, answers,
                                                strict=True):
            raw = candidates[0]
            try:
                review = json.loads(raw)
                validate(review, cfg["schemas"]["semantic_review"])
            except (ValueError, ValidationError) as error:
                review = {"verdict": "unclear", "errors": [str(error)],
                          "reason": "The reviewer did not return a valid verdict."}
            row = {"case_id": record["case_id"], "seed": record["seed"],
                   "messages": messages, "raw_verdict": raw, "review": review}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Review saved events and narration with Qwen.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    args = parser.parse_args()
    judge(load_config(args.config))


if __name__ == "__main__":
    main()
