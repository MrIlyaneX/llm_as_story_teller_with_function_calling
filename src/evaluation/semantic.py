import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from random import Random

from jsonschema import ValidationError, validate
from omegaconf import OmegaConf

from src.config import ROOT, load_config
from src.evaluation.metrics import SCHEMA_VERSION, review_schema, semantic_labels
from src.inference import generate_batch, load_llm


def run(cfg: dict, llm=None) -> list[Path]:
    """Разметить законченные ответы; сохранять каждый небольшой батч отдельно."""
    settings = cfg["review"]
    stamp = datetime.now(timezone.utc).strftime("tcr-%Y%m%d-%H%M%S-%f")
    jobs, outputs = [], []
    for source in settings["runs"]:
        directory = ROOT / source["directory"]
        records = [
            json.loads(line)
            for line in (directory / "records.jsonl").read_text().splitlines()
            if line.strip()
        ]
        target = directory / "reviews" / stamp
        target.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(OmegaConf.create(cfg), target / "settings.yaml")
        output = target / "reviews.jsonl"
        output.touch()
        outputs.append(output)
        skipped = []
        for record in records:
            if (
                source["track"] == "fc"
                and settings["skip_technical_failures"]
                and (
                    record.get("stop_reason") != "complete"
                    or not isinstance(record.get("narration"), str)
                    or not record["narration"].strip()
                )
            ):
                skipped.append(
                    {
                        "case_id": record["case_id"],
                        "seed": record["seed"],
                        "reason": "T cannot pass: no completed narrated turn",
                    }
                )
                continue
            jobs.append((source["track"], record, output))
        (target / "skipped.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in skipped)
        )
    Random(settings["seed"]).shuffle(jobs)
    if jobs and llm is None:
        llm = load_llm(cfg["qwen"]["engine"])
    completed = 0
    # У дорожек разные критерии. Модель не видит названий вариантов и путей.
    for track in ("fc", "world"):
        selected = [job for job in jobs if job[0] == track]
        schema = deepcopy(review_schema(track))
        schema["properties"]["review"] = schema["properties"]["review"]["oneOf"][0]
        schema["additionalProperties"] = False
        for start in range(0, len(selected), settings["batch_size"]):
            batch = selected[start : start + settings["batch_size"]]
            conversations = [
                [
                    {"role": "system", "content": settings["instruction"]},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "track": track,
                                "case_id": record["case_id"],
                                "seed": record["seed"],
                                "evidence": record,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ]
                for _, record, _ in batch
            ]
            answers = generate_batch(
                llm,
                conversations,
                cfg["qwen"]["sampling"],
                template_kwargs=cfg["qwen"]["template_kwargs"],
                schema=schema,
            )
            for (_, record, output), messages, variants in zip(
                batch, conversations, answers, strict=True
            ):
                raw = variants[0]
                try:
                    row = json.loads(raw)
                    validate(row, review_schema(track))
                    checked = semantic_labels(record, row, track)
                    if checked["status"] != "ok":
                        raise ValueError(checked)
                except (ValueError, KeyError, ValidationError) as error:
                    row = {
                        "schema_version": SCHEMA_VERSION,
                        "track": track,
                        "case_id": record["case_id"],
                        "seed": record["seed"],
                        "review": {"status": "judge_error", "error": str(error)},
                    }
                row.update(messages=messages, raw_verdict=raw)
                with output.open("a") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                completed += 1
                print(
                    f"Размечено {completed}/{len(jobs)}: {track} "
                    f"{record['case_id']} seed={record['seed']}",
                    flush=True,
                )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/semantic_review.yaml"
    )
    args = parser.parse_args()
    for output in run(load_config(args.config)):
        print(output)


if __name__ == "__main__":
    main()
