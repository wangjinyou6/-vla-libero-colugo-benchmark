#!/usr/bin/env python3
import argparse
import collections
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import tqdm
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-root", default=os.environ.get("OPENPI_ROOT", "/root/autodl-tmp/openpi"))
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--env-resolution", type=int, default=LIBERO_ENV_RESOLUTION)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--rotate-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--action-debug-jsonl")
    parser.add_argument("--action-debug-limit", type=int, default=3)
    parser.add_argument("--task-suite-name", default="libero_10")
    parser.add_argument(
        "--task-ids",
        help="Optional comma-separated task ids to evaluate, e.g. 0,3,7. Defaults to all tasks.",
    )
    parser.add_argument("--num-trials-per-task", type=int, default=50)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--jsonl-log", required=True)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def should_run(task_id: int, episode_idx: int, trials_per_task: int, shard_rank: int, num_shards: int) -> bool:
    return ((task_id * trials_per_task + episode_idx) % num_shards) == shard_rank


def write_row(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def summarize_action_chunk(action_chunk) -> dict:
    arr = np.asarray(action_chunk, dtype=np.float32)
    summary = {
        "shape": list(arr.shape),
        "finite": bool(np.isfinite(arr).all()),
    }
    if arr.size:
        summary.update(
            {
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
                "mean": float(np.nanmean(arr)),
                "first_action": arr.reshape(-1, arr.shape[-1])[0].tolist() if arr.ndim >= 2 else arr.tolist(),
            }
        )
    return summary


def get_libero_env(task, resolution: int, seed: int):
    task_description = task.language
    task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.openpi_root) / "packages" / "openpi-client" / "src"))

    from openpi_client import image_tools
    from openpi_client import websocket_client_policy

    log_path = Path(args.jsonl_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    action_debug_path = Path(args.action_debug_jsonl) if args.action_debug_jsonl else None
    if action_debug_path is not None:
        action_debug_path.parent.mkdir(parents=True, exist_ok=True)
    action_debug_count = 0

    np.random.seed(args.seed)
    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    max_steps = MAX_STEPS[args.task_suite_name]
    total_planned = task_suite.n_tasks * args.num_trials_per_task
    if args.task_ids:
        task_ids = [int(x) for x in args.task_ids.split(",") if x.strip()]
    else:
        task_ids = list(range(task_suite.n_tasks))
    print(
        f"Evaluating {args.model_name}: shard {args.shard_rank}/{args.num_shards}, "
        f"port {args.port}, {total_planned} total planned episodes",
        flush=True,
    )
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    for task_id in tqdm.tqdm(task_ids, desc="tasks"):
        selected = [
            episode_idx
            for episode_idx in range(args.num_trials_per_task)
            if should_run(task_id, episode_idx, args.num_trials_per_task, args.shard_rank, args.num_shards)
        ]
        if not selected:
            continue

        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, args.env_resolution, args.seed)

        try:
            for episode_idx in tqdm.tqdm(selected, desc=f"task {task_id}", leave=False):
                start_time = time.time()
                success = False
                error = None
                steps = 0
                try:
                    env.reset()
                    action_plan = collections.deque()
                    obs = env.set_init_state(initial_states[episode_idx])

                    for t in range(max_steps + args.num_steps_wait):
                        steps = t + 1
                        if t < args.num_steps_wait:
                            obs, _reward, done, _info = env.step(LIBERO_DUMMY_ACTION)
                            continue

                        if args.rotate_images:
                            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        else:
                            img = np.ascontiguousarray(obs["agentview_image"])
                            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"])
                        img = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                        )
                        wrist_img = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                        )

                        if not action_plan:
                            element = {
                                "observation/image": img,
                                "observation/wrist_image": wrist_img,
                                "observation/state": np.concatenate(
                                    (
                                        obs["robot0_eef_pos"],
                                        quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"],
                                    )
                                ),
                                "prompt": str(task_description),
                            }
                            action_chunk = client.infer(element)["actions"]
                            if action_debug_path is not None and action_debug_count < args.action_debug_limit:
                                write_row(
                                    action_debug_path,
                                    {
                                        "model": args.model_name,
                                        "task_id": task_id,
                                        "episode_idx": episode_idx,
                                        "step": t,
                                        "rotate_images": args.rotate_images,
                                        "summary": summarize_action_chunk(action_chunk),
                                    },
                                )
                                action_debug_count += 1
                            if len(action_chunk) < args.replan_steps:
                                raise RuntimeError(
                                    f"Policy predicted {len(action_chunk)} actions, less than replan_steps={args.replan_steps}"
                                )
                            action_plan.extend(action_chunk[: args.replan_steps])

                        action = action_plan.popleft()
                        obs, _reward, done, _info = env.step(action.tolist())
                        if done:
                            success = True
                            break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"

                row = {
                    "model": args.model_name,
                    "task_suite": args.task_suite_name,
                    "task_id": task_id,
                    "task_name": task_description,
                    "episode_idx": episode_idx,
                    "global_episode_idx": task_id * args.num_trials_per_task + episode_idx,
                    "success": bool(success),
                    "seed": args.seed,
                    "num_steps": steps,
                    "elapsed_sec": round(time.time() - start_time, 3),
                    "shard_rank": args.shard_rank,
                    "num_shards": args.num_shards,
                    "error": error,
                }
                write_row(log_path, row)
                print(json.dumps(row, sort_keys=True), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
