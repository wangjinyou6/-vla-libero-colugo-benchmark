#!/usr/bin/env python3
import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch
import tqdm
from libero.libero import benchmark
from PIL import Image


MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.environ.get("RYNNVLA_ROOT", "/root/autodl-tmp/WorldVLA-official"))
    parser.add_argument("--model-name", default="worldvla")
    parser.add_argument("--resume-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--task-suite-name", default="libero_10")
    parser.add_argument("--num-trials-per-task", type=int, default=50)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--jsonl-log", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--his", default="his_2_third_view_wrist_w_state")
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--time-horizon", type=int, default=10)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--z-loss-weight", type=float, default=1e-5)
    parser.add_argument("--suppress-model-prints", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def should_run(task_id: int, episode_idx: int, trials_per_task: int, shard_rank: int, num_shards: int) -> bool:
    return ((task_id * trials_per_task + episode_idx) % num_shards) == shard_rank


def write_row(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def load_completed(path: Path) -> set[tuple[int, int]]:
    completed = set()
    if not path.exists():
        return completed
    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                completed.add((int(row["task_id"]), int(row["episode_idx"])))
            except Exception as exc:
                raise ValueError(f"Could not parse existing log {path}:{line_no}") from exc
    return completed


def unnorm_action_min_max(action: np.ndarray) -> np.ndarray:
    min_values = np.array([-0.9375, -0.9375, -0.9375, -0.24214286, -0.375, -0.36428571, -1.0])
    max_values = np.array([0.9375, 0.9375, 0.9375, 0.34821429, 0.375, 0.375, 1.0])
    if action.shape[0] > 7:
        action = action[:7]
    return (action + 1) / 2 * (max_values - min_values + 1e-8) + min_values


@contextlib.contextmanager
def maybe_suppress_stdout(enabled: bool):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def main() -> None:
    warnings.filterwarnings("ignore", message="The attention mask and the pad token id were not set.*")
    warnings.filterwarnings("ignore", message="A decoder-only architecture is being used.*")
    try:
        from transformers import logging as hf_logging

        hf_logging.set_verbosity_error()
    except Exception:
        pass

    args = parse_args()
    repo_root = Path(args.repo_root)
    code_root = repo_root / "rynnvla-002"
    os.chdir(code_root)
    sys.path.insert(0, str(code_root))
    sys.path.insert(0, str(repo_root))

    from data.pre_tokenize_action_state import ItemProcessor
    from libero_util.Chameleon_utils import get_action_Chameleon_dis_awm_ck_continous_action
    from libero_util.libero_utils import (
        get_libero_dummy_action,
        get_libero_env,
        get_libero_image,
        quat2axisangle,
    )
    from model import ChameleonXLLMXForConditionalGeneration_ck_action_head

    log_path = Path(args.jsonl_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(log_path)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = ChameleonXLLMXForConditionalGeneration_ck_action_head.from_pretrained(
        args.resume_path,
        action_dim=args.action_dim,
        time_horizon=args.time_horizon,
        max_position_embeddings=args.max_seq_len,
        mask_image_logits=False,
        dropout=args.dropout,
        z_loss_weight=args.z_loss_weight,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    model = model.to(device)
    model.eval()
    item_processor = ItemProcessor(target_size=args.resolution, tokenizer=args.tokenizer_path)

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    max_steps = MAX_STEPS[args.task_suite_name]
    total_planned = task_suite.n_tasks * args.num_trials_per_task
    print(
        f"Evaluating {args.model_name}: shard {args.shard_rank}/{args.num_shards}, "
        f"{total_planned} total planned episodes, {len(completed)} already logged",
        flush=True,
    )

    for task_id in tqdm.tqdm(range(task_suite.n_tasks), desc="tasks"):
        selected = [
            episode_idx
            for episode_idx in range(args.num_trials_per_task)
            if should_run(task_id, episode_idx, args.num_trials_per_task, args.shard_rank, args.num_shards)
            and (task_id, episode_idx) not in completed
        ]
        if not selected:
            continue

        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, resolution=args.resolution)

        try:
            for episode_idx in tqdm.tqdm(selected, desc=f"task {task_id}", leave=False):
                start_time = time.time()
                success = False
                error = None
                steps = 0
                model_queries = 0
                try:
                    env.reset()
                    obs = env.set_init_state(initial_states[episode_idx])
                    his_img = []
                    his_wrist_img = []
                    his_action = []
                    actions_ck = []

                    for t in range(max_steps + args.num_steps_wait):
                        steps = t + 1
                        if t < args.num_steps_wait:
                            obs, _reward, done, _info = env.step(get_libero_dummy_action())
                            continue

                        img = get_libero_image(obs, args.resolution)
                        wrist_img = get_libero_image(obs, args.resolution, "robot0_eye_in_hand_image")
                        state = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        )
                        cur_img = Image.fromarray(img)
                        cur_wrist_img = Image.fromarray(wrist_img)

                        if len(actions_ck) == 0:
                            with maybe_suppress_stdout(args.suppress_model_prints):
                                pred_actions = get_action_Chameleon_dis_awm_ck_continous_action(
                                    model,
                                    cur_img,
                                    cur_wrist_img,
                                    task_description,
                                    item_processor,
                                    his_img,
                                    his_wrist_img,
                                    state,
                                    his_action,
                                    args.his,
                                    args.action_steps,
                                )
                            model_queries += 1
                            for pred_action in pred_actions:
                                actions_ck.append(pred_action.cpu().float().detach().numpy())

                        if not actions_ck:
                            raise RuntimeError("RynnVLA/WorldVLA returned no action")

                        action_normed = actions_ck.pop(0)
                        action = unnorm_action_min_max(action_normed)
                        obs, _reward, done, _info = env.step(action.tolist())

                        his_img.append(cur_img)
                        his_wrist_img.append(cur_wrist_img)
                        his_action.append(action_normed)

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
                    "his": args.his,
                    "action_steps": args.action_steps,
                    "time_horizon": args.time_horizon,
                    "model_queries": model_queries,
                    "error": error,
                }
                write_row(log_path, row)
                print(json.dumps(row, sort_keys=True), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
