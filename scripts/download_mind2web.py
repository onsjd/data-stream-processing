"""Download the Mind2Web test set at the pinned revision and check its size.

The notebooks do this step themselves. Use this script to get the data outside Colab.
"""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

REVISION = "17ece8eb89862368edc0cc806acee6fca5163474"
# The password is published by the dataset authors. It keeps the test set out of training crawls.
PASSWORD = b"mind2web"
EXPECTED = {"test_task": (252, 2094), "test_website": (177, 1373), "test_domain": (912, 5911)}


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/mind2web")
    target.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download("osunlp/Mind2Web", "test.zip", repo_type="dataset", revision=REVISION)
    with ZipFile(archive) as source:
        source.extractall(target, pwd=PASSWORD)
    for folder, expected in EXPECTED.items():
        tasks = steps = 0
        for path in sorted((target / folder).glob("*.json")):
            records = json.loads(path.read_text(encoding="utf-8"))
            tasks += len(records)
            steps += sum(len(record["actions"]) for record in records)
        if (tasks, steps) != expected:
            raise SystemExit(f"{folder}: found {(tasks, steps)}, expected {expected}")
        print(f"{folder}: {tasks} tasks, {steps} steps")


if __name__ == "__main__":
    main()
