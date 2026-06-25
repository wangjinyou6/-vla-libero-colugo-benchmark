#!/usr/bin/env python3
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path


def load_rows(logs_dir: Path, model: str) -> list[dict]:
    rows = {}
    for path in sorted((logs_dir / model).glob("run_shard_*.jsonl")):
        with path.open(errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = (row.get("model"), int(row["task_id"]), int(row["episode_idx"]))
                rows[key] = row
    return list(rows.values())


def print_once(logs_dir: Path, models: list[str], expected_trials: int) -> None:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] progress")
    for model in models:
        rows = load_rows(logs_dir, model)
        succ = sum(1 for row in rows if row.get("success"))
        errs = sum(1 for row in rows if row.get("error"))
        rate = succ / len(rows) if rows else 0.0
        print(f"{model}: {succ}/{len(rows)} success={rate:.4f} errors={errs}")
        by_task = defaultdict(list)
        for row in rows:
            by_task[int(row["task_id"])].append(row)
        cells = []
        for task_id in range(10):
            items = by_task.get(task_id, [])
            task_succ = sum(1 for row in items if row.get("success"))
            cells.append(f"t{task_id}:{task_succ}/{len(items)}/{expected_trials}")
        print("  " + " ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--expected-trials-per-task", type=int, default=50)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    while True:
        print_once(logs_dir, args.models, args.expected_trials_per_task)
        if not args.watch:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
