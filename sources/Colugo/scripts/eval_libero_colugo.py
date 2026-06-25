#!/usr/bin/env python3
"""Evaluate a Colugo checkpoint on LIBERO with one worker per GPU."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any


EPISODE_FIELDS = [
    "task_id",
    "task_name",
    "task_description",
    "episode_idx",
    "init_state_idx",
    "success",
    "steps",
    "exception",
    "elapsed_s",
    "worker_rank",
    "gpu_id",
]


TASK_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="/root/autodl-fs/xyx_file/colugo_pretrained/checkpoints/step-020000-epoch-18-loss=0.0713.pt",
    )
    parser.add_argument(
        "--stats_path",
        default="/root/autodl-fs/xyx_file/colugo_pretrained/dataset_statistics_libero.json",
    )
    parser.add_argument("--unnorm_key", default="libero_10_no_noops")
    parser.add_argument("--colugo_root", default="/root/autodl-tmp/Colugo")
    parser.add_argument("--libero_root", default="/root/autodl-tmp/LIBERO")
    parser.add_argument("--task_suite_name", default="libero_10")
    parser.add_argument("--num_trials_per_task", type=int, default=50)
    parser.add_argument("--task_ids", default="0-9", help="Comma/range task ids, e.g. 0,2,4-7.")
    parser.add_argument("--gpus", default="all", help="'all' or comma-separated physical GPU ids.")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--local_log_dir", default="/root/autodl-fs/xyx_file/libero_eval")
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--env_img_res", type=int, default=256)
    parser.add_argument("--open_loop_steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--action_model_type", default="DiT-L")
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--Ta", type=int, default=16)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--save_videos", choices=["none", "failures", "all"], default="none")
    parser.add_argument("--load_stagger_seconds", type=float, default=10.0)
    parser.add_argument("--cpu_threads_per_worker", type=int, default=8)
    parser.add_argument("--resume", action="store_true")

    # Internal worker args.
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--assignment_file", default="")
    parser.add_argument("--worker_rank", type=int, default=0)
    parser.add_argument("--gpu_id", default="")
    return parser.parse_args()


def now_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_id_spec(spec: str) -> list[int]:
    ids: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = [int(x) for x in part.split("-", 1)]
            ids.extend(range(start, end + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def discover_gpus() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return ["0"]


def parse_gpus(spec: str) -> list[str]:
    if spec == "all":
        return discover_gpus()
    return [gpu.strip() for gpu in spec.split(",") if gpu.strip()]


def git_commit(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def ensure_libero_config(args: argparse.Namespace, output_dir: Path) -> Path:
    libero_pkg_root = Path(args.libero_root) / "libero" / "libero"
    config_dir = output_dir / "libero_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir = output_dir / "unused_datasets"
    datasets_dir.mkdir(exist_ok=True)
    config_file = config_dir / "config.yaml"
    config_file.write_text(
        "\n".join(
            [
                f"benchmark_root: {libero_pkg_root}",
                f"bddl_files: {libero_pkg_root / 'bddl_files'}",
                f"init_states: {libero_pkg_root / 'init_files'}",
                f"datasets: {datasets_dir}",
                f"assets: {libero_pkg_root / 'assets'}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_dir


def read_completed(output_dir: Path) -> set[tuple[int, int]]:
    completed: set[tuple[int, int]] = set()
    for path in [output_dir / "episodes.csv", *sorted(output_dir.glob("worker_*_episodes.csv"))]:
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    completed.add((int(row["task_id"]), int(row["episode_idx"])))
                except Exception:
                    pass
    return completed


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_assignments(args: argparse.Namespace, output_dir: Path) -> list[dict[str, int]]:
    task_ids = parse_id_spec(args.task_ids)
    completed = read_completed(output_dir) if args.resume else set()
    assignments = []
    for task_id in task_ids:
        for episode_idx in range(args.num_trials_per_task):
            if (task_id, episode_idx) in completed:
                continue
            assignments.append({"task_id": task_id, "episode_idx": episode_idx})
    return assignments


def split_assignments(assignments: list[dict[str, int]], n_workers: int) -> list[list[dict[str, int]]]:
    chunks = [[] for _ in range(n_workers)]
    for idx, item in enumerate(assignments):
        chunks[idx % n_workers].append(item)
    return chunks


def setup_worker_imports(args: argparse.Namespace, output_dir: Path) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["LIBERO_CONFIG_PATH"] = str(ensure_libero_config(args, output_dir))
    for path in [args.colugo_root, args.libero_root]:
        if path not in sys.path:
            sys.path.insert(0, path)


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_colugo(args: argparse.Namespace):
    import json as _json
    import inspect
    import torch
    from transformers.modeling_utils import PreTrainedModel
    from prismatic.models.vlms.prismatic import PrismaticVLM
    from vla import load_vla

    # Transformers 4.43 expects this PreTrainedModel compatibility flag during generate().
    if not hasattr(PrismaticVLM, "_supports_cache_class"):
        PrismaticVLM._supports_cache_class = False

    resize_sig = inspect.signature(PreTrainedModel.resize_token_embeddings)
    if "mean_resizing" not in resize_sig.parameters:
        original_resize = PreTrainedModel.resize_token_embeddings

        def resize_without_mean_resizing(self, *resize_args, **resize_kwargs):
            resize_kwargs.pop("mean_resizing", None)
            return original_resize(self, *resize_args, **resize_kwargs)

        PreTrainedModel.resize_token_embeddings = resize_without_mean_resizing

    with open(args.stats_path, "r", encoding="utf-8") as f:
        norm_stats = _json.load(f)
    if args.unnorm_key not in norm_stats:
        raise KeyError(f"Missing unnorm_key {args.unnorm_key}; available keys: {list(norm_stats)}")

    model = load_vla(
        args.checkpoint,
        load_for_training=False,
        action_model_type=args.action_model_type,
        action_dim=args.action_dim,
        Ta=args.Ta,
    )
    model.norm_stats = norm_stats
    if args.use_bf16:
        model.vlm = model.vlm.to(torch.bfloat16)
    model = model.to("cuda").eval()
    return model


def get_libero_env(task, resolution: int):
    import os as _os
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task_bddl_file = _os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)
    return env, task.language


def get_libero_image(obs, image_key: str = "agentview_image"):
    img = obs[image_key]
    return img[::-1, ::-1]


def dummy_action() -> list[float]:
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def process_action_for_libero(action):
    import numpy as np

    # Colugo's LIBERO data keeps the gripper in the env-native -1/+1 space.
    # Requesting calvin_deploy=True in predict_action already thresholds it that way.
    return np.asarray(action, dtype=np.float64).copy()


def save_rollout_video(path: Path, images: list[Any]) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=30)
    for img in images:
        writer.append_data(img)
    writer.close()


def run_episode(args: argparse.Namespace, model, env, task_description: str, init_state, episode_seed: int):
    import numpy as np
    from PIL import Image

    set_seed(episode_seed)
    env.reset()
    obs = env.set_init_state(init_state)
    max_steps = args.max_steps or TASK_MAX_STEPS[args.task_suite_name]
    replay_images = []
    action_queue: list[np.ndarray] = []
    t = 0
    success = False
    exception = ""

    try:
        while t < max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(dummy_action())
                success = bool(done)
                t += 1
                continue

            img = get_libero_image(obs)
            if args.save_videos != "none":
                replay_images.append(img)

            if not action_queue:
                pil_img = Image.fromarray(img)
                actions, _ = model.predict_action(
                    image=pil_img,
                    instruction=task_description,
                    unnorm_key=args.unnorm_key,
                    calvin_deploy=True,
                    do_sample=False,
                )
                action_queue.extend([np.asarray(a) for a in actions[: args.open_loop_steps]])

            action = process_action_for_libero(action_queue.pop(0))
            obs, _, done, _ = env.step(action.tolist())
            success = bool(done)
            if success:
                break
            t += 1
    except Exception as exc:
        exception = repr(exc)

    return success, t, exception, replay_images


def worker_main(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    setup_worker_imports(args, output_dir)

    import numpy as np
    import torch
    from libero.libero import benchmark

    torch.set_num_threads(max(1, args.cpu_threads_per_worker))
    set_seed(args.seed + args.worker_rank)

    assignment_path = Path(args.assignment_file)
    assignments = json.loads(assignment_path.read_text(encoding="utf-8"))
    worker_csv = output_dir / f"worker_{args.worker_rank:02d}_episodes.csv"
    worker_log = output_dir / f"worker_{args.worker_rank:02d}.log"

    def log(message: str) -> None:
        line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] [worker {args.worker_rank} gpu {args.gpu_id}] {message}"
        print(line, flush=True)
        with worker_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"starting with {len(assignments)} assignments")
    if not assignments:
        return 0

    model = load_colugo(args)
    log("model loaded")

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    field_exists = worker_csv.exists()
    with worker_csv.open("a", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=EPISODE_FIELDS)
        if not field_exists:
            writer.writeheader()
            f_csv.flush()

        by_task: dict[int, list[int]] = {}
        for item in assignments:
            by_task.setdefault(int(item["task_id"]), []).append(int(item["episode_idx"]))

        total_done = 0
        for task_id in sorted(by_task):
            task = task_suite.get_task(task_id)
            init_states = task_suite.get_task_init_states(task_id)
            env, task_description = get_libero_env(task, args.env_img_res)
            log(f"task {task_id}: {task.problem} | episodes={len(by_task[task_id])}")
            try:
                for episode_idx in sorted(by_task[task_id]):
                    start = time.time()
                    init_state = init_states[episode_idx]
                    episode_seed = args.seed + task_id * 1000 + episode_idx
                    success, steps, exception, replay_images = run_episode(
                        args, model, env, task_description, init_state, episode_seed
                    )
                    elapsed = time.time() - start
                    if args.save_videos == "all" or (args.save_videos == "failures" and not success):
                        safe_task = task.problem.lower().replace(" ", "_")[:80]
                        video_path = (
                            output_dir
                            / "videos"
                            / f"task={task_id:02d}--episode={episode_idx:02d}--success={int(success)}--{safe_task}.mp4"
                        )
                        save_rollout_video(video_path, replay_images)

                    row = {
                        "task_id": task_id,
                        "task_name": task.problem,
                        "task_description": task_description,
                        "episode_idx": episode_idx,
                        "init_state_idx": episode_idx,
                        "success": int(success),
                        "steps": int(steps),
                        "exception": exception,
                        "elapsed_s": f"{elapsed:.3f}",
                        "worker_rank": args.worker_rank,
                        "gpu_id": args.gpu_id,
                    }
                    writer.writerow(row)
                    f_csv.flush()
                    total_done += 1
                    log(
                        f"task={task_id:02d} episode={episode_idx:02d} "
                        f"success={int(success)} steps={steps} elapsed={elapsed:.1f}s exception={exception[:120]}"
                    )
            finally:
                if hasattr(env, "close"):
                    env.close()
        log(f"finished {total_done} episodes")
    return 0


def merge_outputs(args: argparse.Namespace, output_dir: Path, started_at: str, ended_at: str) -> None:
    rows: list[dict[str, str]] = []
    seen: set[tuple[int, int]] = set()
    for path in sorted(output_dir.glob("worker_*_episodes.csv")):
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (int(row["task_id"]), int(row["episode_idx"]))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
    rows.sort(key=lambda r: (int(r["task_id"]), int(r["episode_idx"])))

    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    task_rows = []
    for task_id in sorted({int(r["task_id"]) for r in rows}):
        task_ep = [r for r in rows if int(r["task_id"]) == task_id]
        successes = sum(int(r["success"]) for r in task_ep)
        trials = len(task_ep)
        success_steps = [int(r["steps"]) for r in task_ep if int(r["success"])]
        all_steps = [int(r["steps"]) for r in task_ep]
        task_rows.append(
            {
                "task_id": task_id,
                "task_name": task_ep[0]["task_name"] if task_ep else "",
                "task_description": task_ep[0]["task_description"] if task_ep else "",
                "successes": successes,
                "trials": trials,
                "success_rate": f"{(successes / trials if trials else 0.0):.6f}",
                "mean_steps_success": f"{(sum(success_steps) / len(success_steps) if success_steps else 0.0):.3f}",
                "mean_steps_all": f"{(sum(all_steps) / len(all_steps) if all_steps else 0.0):.3f}",
            }
        )

    with (output_dir / "task_scores.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [
            "task_id",
            "task_name",
            "task_description",
            "successes",
            "trials",
            "success_rate",
            "mean_steps_success",
            "mean_steps_all",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(task_rows)

    total_successes = sum(int(r["success"]) for r in rows)
    total_trials = len(rows)
    summary = {
        "started_at": started_at,
        "ended_at": ended_at,
        "checkpoint": args.checkpoint,
        "stats_path": args.stats_path,
        "unnorm_key": args.unnorm_key,
        "task_suite_name": args.task_suite_name,
        "num_trials_per_task": args.num_trials_per_task,
        "task_ids": parse_id_spec(args.task_ids),
        "gpus": parse_gpus(args.gpus),
        "total_successes": total_successes,
        "total_trials": total_trials,
        "success_rate": total_successes / total_trials if total_trials else 0.0,
        "tasks": task_rows,
        "colugo_commit": git_commit(Path(args.colugo_root)),
        "libero_commit": git_commit(Path(args.libero_root)),
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "summary.json", summary)


def main() -> int:
    args = parse_args()
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        run_name = f"colugo_step020000_epoch18_libero10_50x10_{now_stamp()}"
        output_dir = Path(args.local_log_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)

    if args.worker:
        return worker_main(args)

    started_at = dt.datetime.now().isoformat(timespec="seconds")
    ensure_libero_config(args, output_dir)
    for required in [args.checkpoint, args.stats_path, args.colugo_root, args.libero_root]:
        if not Path(required).exists():
            raise FileNotFoundError(required)
    with open(args.stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    if args.unnorm_key not in stats:
        raise KeyError(f"Missing unnorm_key {args.unnorm_key}; available: {list(stats)}")

    gpus = parse_gpus(args.gpus)
    assignments = build_assignments(args, output_dir)
    if not assignments:
        print(f"No pending assignments. Merging existing outputs in {output_dir}")
        merge_outputs(args, output_dir, started_at, dt.datetime.now().isoformat(timespec="seconds"))
        return 0

    chunks = split_assignments(assignments, len(gpus))
    write_json(
        output_dir / "launch_config.json",
        {
            "args": vars(args),
            "gpus": gpus,
            "num_assignments": len(assignments),
            "assignments_per_worker": [len(c) for c in chunks],
            "started_at": started_at,
        },
    )

    procs = []
    env_base = os.environ.copy()
    env_base.setdefault("PYOPENGL_PLATFORM", "egl")
    env_base.setdefault("MUJOCO_GL", "egl")
    env_base["PYTHONPATH"] = f"{args.colugo_root}:{args.libero_root}:{env_base.get('PYTHONPATH', '')}"
    env_base["TOKENIZERS_PARALLELISM"] = "false"
    env_base["OMP_NUM_THREADS"] = str(args.cpu_threads_per_worker)
    env_base["MKL_NUM_THREADS"] = str(args.cpu_threads_per_worker)

    for rank, (gpu, chunk) in enumerate(zip(gpus, chunks)):
        assignment_file = output_dir / f"worker_{rank:02d}_assignments.json"
        write_json(assignment_file, chunk)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--assignment_file",
            str(assignment_file),
            "--worker_rank",
            str(rank),
            "--gpu_id",
            str(gpu),
            "--output_dir",
            str(output_dir),
            "--checkpoint",
            args.checkpoint,
            "--stats_path",
            args.stats_path,
            "--unnorm_key",
            args.unnorm_key,
            "--colugo_root",
            args.colugo_root,
            "--libero_root",
            args.libero_root,
            "--task_suite_name",
            args.task_suite_name,
            "--num_trials_per_task",
            str(args.num_trials_per_task),
            "--task_ids",
            args.task_ids,
            "--num_steps_wait",
            str(args.num_steps_wait),
            "--env_img_res",
            str(args.env_img_res),
            "--open_loop_steps",
            str(args.open_loop_steps),
            "--seed",
            str(args.seed),
            "--action_model_type",
            args.action_model_type,
            "--action_dim",
            str(args.action_dim),
            "--Ta",
            str(args.Ta),
            "--save_videos",
            args.save_videos,
            "--cpu_threads_per_worker",
            str(args.cpu_threads_per_worker),
        ]
        if args.max_steps is not None:
            cmd += ["--max_steps", str(args.max_steps)]
        if args.use_bf16:
            cmd += ["--use_bf16"]

        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        stdout_path = output_dir / f"worker_{rank:02d}.stdout"
        stdout_f = stdout_path.open("w", encoding="utf-8")
        print(f"Launching worker {rank} on GPU {gpu}: {len(chunk)} episodes")
        procs.append((rank, gpu, subprocess.Popen(cmd, env=env, stdout=stdout_f, stderr=subprocess.STDOUT), stdout_f))
        if rank != len(gpus) - 1 and args.load_stagger_seconds > 0:
            time.sleep(args.load_stagger_seconds)

    failures = []
    try:
        for rank, gpu, proc, stdout_f in procs:
            rc = proc.wait()
            stdout_f.close()
            if rc != 0:
                failures.append((rank, gpu, rc))
                print(f"Worker {rank} on GPU {gpu} failed with return code {rc}")
            else:
                print(f"Worker {rank} on GPU {gpu} finished")
    finally:
        for _, _, proc, stdout_f in procs:
            if proc.poll() is None:
                proc.terminate()
            if not stdout_f.closed:
                stdout_f.close()

    ended_at = dt.datetime.now().isoformat(timespec="seconds")
    merge_outputs(args, output_dir, started_at, ended_at)
    if failures:
        raise RuntimeError(f"Worker failures: {failures}. Partial outputs merged in {output_dir}")
    print(f"Evaluation complete. Results: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
