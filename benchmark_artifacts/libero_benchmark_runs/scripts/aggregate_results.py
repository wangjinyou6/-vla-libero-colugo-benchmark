#!/usr/bin/env python3
import argparse
import csv
import json
import pathlib
from collections import defaultdict


DEFAULT_MODELS = ["openvla", "openvla-oft", "pi0", "pi0-fast", "pi0.5", "univla", "worldvla"]


def row_key(row: dict) -> tuple:
    return (
        row.get("model"),
        row.get("task_suite", "libero_10"),
        int(row.get("task_id")),
        int(row.get("episode_idx")),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", default="/root/autodl-tmp/libero_benchmark_runs/logs")
    parser.add_argument("--out-dir", default="/root/autodl-tmp/libero_benchmark_runs/results")
    parser.add_argument("--expected-models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--expected-tasks", type=int, default=10)
    parser.add_argument("--expected-trials-per-task", type=int, default=50)
    args = parser.parse_args()

    logs_dir = pathlib.Path(args.logs_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_rows = {}
    duplicates = []
    for path in sorted(logs_dir.rglob("run_shard_*.jsonl")):
        with path.open() as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = row_key(row)
                if key in unique_rows:
                    duplicates.append({"key": key, "kept": str(path), "line": line_no})
                unique_rows[key] = row

    rows = sorted(unique_rows.values(), key=row_key)

    by_task = defaultdict(list)
    for row in rows:
        by_task[(row["model"], row["task_id"], row["task_name"])].append(row)

    task_rows = []
    for (model, task_id, task_name), items in sorted(by_task.items()):
        successes = sum(1 for item in items if item.get("success"))
        episodes = len(items)
        task_rows.append(
            {
                "model": model,
                "task_id": task_id,
                "task_name": task_name,
                "episodes": episodes,
                "successes": successes,
                "success_rate": successes / episodes if episodes else 0.0,
            }
        )

    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    summary_rows = []
    for model, items in sorted(by_model.items()):
        successes = sum(1 for item in items if item.get("success"))
        episodes = len(items)
        summary_rows.append(
            {
                "model": model,
                "episodes": episodes,
                "successes": successes,
                "success_rate": successes / episodes if episodes else 0.0,
            }
        )

    with (out_dir / "libero10_task_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "task_id", "task_name", "episodes", "successes", "success_rate"])
        writer.writeheader()
        writer.writerows(task_rows)

    with (out_dir / "libero10_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "episodes", "successes", "success_rate"])
        writer.writeheader()
        writer.writerows(summary_rows)

    completeness_rows = []
    task_lookup = {(row["model"], int(row["task_id"])): row for row in task_rows}
    for model in args.expected_models:
        for task_id in range(args.expected_tasks):
            task_row = task_lookup.get((model, task_id))
            episodes = task_row["episodes"] if task_row else 0
            completeness_rows.append(
                {
                    "model": model,
                    "task_id": task_id,
                    "episodes": episodes,
                    "expected_episodes": args.expected_trials_per_task,
                    "complete": episodes == args.expected_trials_per_task,
                }
            )

    with (out_dir / "libero10_completeness.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "task_id", "episodes", "expected_episodes", "complete"],
        )
        writer.writeheader()
        writer.writerows(completeness_rows)

    with (out_dir / "libero10_results.json").open("w") as f:
        json.dump(
            {
                "summary": summary_rows,
                "tasks": task_rows,
                "episodes": rows,
                "duplicates_deduped": duplicates,
                "completeness": completeness_rows,
            },
            f,
            indent=2,
        )

    with (out_dir / "libero10_summary.md").open("w") as f:
        f.write("# LIBERO-10 Benchmark Summary\n\n")
        f.write("| Model | Successes | Episodes | Success Rate |\n")
        f.write("|---|---:|---:|---:|\n")
        for row in sorted(summary_rows, key=lambda x: x["success_rate"], reverse=True):
            f.write(f"| {row['model']} | {row['successes']} | {row['episodes']} | {row['success_rate']:.4f} |\n")
        incomplete = [row for row in completeness_rows if not row["complete"]]
        f.write("\n## Completeness\n\n")
        if incomplete:
            f.write("| Model | Task | Episodes | Expected |\n")
            f.write("|---|---:|---:|---:|\n")
            for row in incomplete:
                f.write(
                    f"| {row['model']} | {row['task_id']} | {row['episodes']} | "
                    f"{row['expected_episodes']} |\n"
                )
        else:
            f.write("All expected model/task cells are complete.\n")
        if duplicates:
            f.write(f"\nDeduplicated {len(duplicates)} repeated model/task/episode rows.\n")

    incomplete_count = sum(1 for row in completeness_rows if not row["complete"])
    print(f"wrote {out_dir} ({len(rows)} unique episodes, {incomplete_count} incomplete cells)")


if __name__ == "__main__":
    main()
