#!/usr/bin/env python3
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def row_key(row: dict) -> tuple[str, str, int, int]:
    return (
        str(row.get("model")),
        str(row.get("task_suite", "libero_10")),
        int(row["task_id"]),
        int(row["episode_idx"]),
    )


def load_rows(logs_dir: Path) -> tuple[list[dict], list[dict]]:
    unique_rows = {}
    duplicates = []
    for path in sorted(logs_dir.rglob("run_shard_*.jsonl")):
        with path.open(errors="replace") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = row_key(row)
                if key in unique_rows:
                    duplicates.append({"key": key, "kept_from": str(path), "line": line_no})
                unique_rows[key] = row
    return sorted(unique_rows.values(), key=row_key), duplicates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--expected-tasks", type=int, default=10)
    parser.add_argument("--expected-trials-per-task", type=int, default=50)
    parser.add_argument("--task-suite", default="libero_10")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, duplicates = load_rows(logs_dir)
    rows = [r for r in rows if r.get("model") in set(args.models) and r.get("task_suite", args.task_suite) == args.task_suite]

    by_model = defaultdict(list)
    by_task = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
        by_task[(row["model"], int(row["task_id"]), row.get("task_name", ""))].append(row)

    summary_rows = []
    for model in args.models:
        items = by_model.get(model, [])
        successes = sum(1 for item in items if item.get("success"))
        errors = sum(1 for item in items if item.get("error"))
        summary_rows.append(
            {
                "model": model,
                "successes": successes,
                "episodes": len(items),
                "errors": errors,
                "success_rate": successes / len(items) if items else 0.0,
            }
        )

    task_rows = []
    completeness_rows = []
    for model in args.models:
        for task_id in range(args.expected_tasks):
            matches = [
                (task_name, items)
                for (m, tid, task_name), items in by_task.items()
                if m == model and tid == task_id
            ]
            task_name = matches[0][0] if matches else ""
            items = matches[0][1] if matches else []
            successes = sum(1 for item in items if item.get("success"))
            errors = sum(1 for item in items if item.get("error"))
            task_rows.append(
                {
                    "model": model,
                    "task_id": task_id,
                    "task_name": task_name,
                    "successes": successes,
                    "episodes": len(items),
                    "errors": errors,
                    "success_rate": successes / len(items) if items else 0.0,
                }
            )
            completeness_rows.append(
                {
                    "model": model,
                    "task_id": task_id,
                    "episodes": len(items),
                    "expected_episodes": args.expected_trials_per_task,
                    "complete": len(items) == args.expected_trials_per_task,
                }
            )

    with (out_dir / "verified_libero10_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "successes", "episodes", "errors", "success_rate"])
        writer.writeheader()
        writer.writerows(summary_rows)

    with (out_dir / "verified_libero10_task_rates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "task_id", "task_name", "successes", "episodes", "errors", "success_rate"],
        )
        writer.writeheader()
        writer.writerows(task_rows)

    result = {
        "summary": summary_rows,
        "tasks": task_rows,
        "episodes": rows,
        "completeness": completeness_rows,
        "duplicates_deduped": duplicates,
    }
    with (out_dir / "verified_libero10_results.json").open("w") as f:
        json.dump(result, f, indent=2, sort_keys=True)

    incomplete = [row for row in completeness_rows if not row["complete"]]
    with (out_dir / "verified_libero10_summary.md").open("w") as f:
        f.write("# Verified LIBERO-10 Summary\n\n")
        f.write("| Model | Successes | Episodes | Errors | Success Rate |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for row in sorted(summary_rows, key=lambda x: x["success_rate"], reverse=True):
            f.write(
                f"| {row['model']} | {row['successes']} | {row['episodes']} | "
                f"{row['errors']} | {row['success_rate']:.4f} |\n"
            )
        f.write("\n## Per Task\n\n")
        f.write("| Model | Task | Successes | Episodes | Errors | Success Rate |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for row in task_rows:
            f.write(
                f"| {row['model']} | {row['task_id']} | {row['successes']} | {row['episodes']} | "
                f"{row['errors']} | {row['success_rate']:.4f} |\n"
            )
        if incomplete:
            f.write("\n## Incomplete Cells\n\n")
            f.write("| Model | Task | Episodes | Expected |\n")
            f.write("|---|---:|---:|---:|\n")
            for row in incomplete:
                f.write(f"| {row['model']} | {row['task_id']} | {row['episodes']} | {row['expected_episodes']} |\n")
        else:
            f.write("\nAll requested model/task cells are complete.\n")

    print(f"wrote {out_dir} ({len(rows)} rows, {len(incomplete)} incomplete cells)")
    if args.strict and incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
