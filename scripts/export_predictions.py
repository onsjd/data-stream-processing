"""Convert the saved patches to the prediction files expected by the official SWE-Bench harness.

Writes one JSONL file per run and condition to predictions/.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "swebench"
OUTPUT = ROOT / "predictions"


def write(run, predictions):
    """Write the two conditions of one run to separate files."""
    for condition in ("No Memory", "ReasoningBank"):
        rows = [
            {
                "instance_id": row["instance_id"],
                "model_name_or_path": condition.replace(" ", "_"),
                "model_patch": row["model_patch"] or "",
            }
            for row in predictions
            if row["condition"] == condition
        ]
        path = OUTPUT / f"{run}_{condition.replace(' ', '_')}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(path.relative_to(ROOT), len(rows), "patches")


def main():
    OUTPUT.mkdir(exist_ok=True)
    trials = json.loads((RESULTS / "patches_3_trials.json").read_text(encoding="utf-8"))["trials"]
    for number, trial in enumerate(trials, start=1):
        write(f"trial{number}", trial["predictions"])
    write("other_projects", json.loads((RESULTS / "patches_17_tasks.json").read_text(encoding="utf-8"))["predictions"])


if __name__ == "__main__":
    main()
