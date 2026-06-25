#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import tqdm
from libero.libero import benchmark


MAX_STEPS = {
    "libero_spatial": 240,
    "libero_object": 300,
    "libero_goal": 320,
    "libero_10": 550,
    "libero_90": 420,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.environ.get("UNIVLA_ROOT", "/root/autodl-tmp/UniVLA"))
    parser.add_argument("--model-name", default="univla")
    parser.add_argument("--pretrained-checkpoint", required=True)
    parser.add_argument("--action-decoder-path", required=True)
    parser.add_argument("--task-suite-name", default="libero_10")
    parser.add_argument("--num-trials-per-task", type=int, default=50)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--jsonl-log", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--center-crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    return parser.parse_args()


def should_run(task_id: int, episode_idx: int, trials_per_task: int, shard_rank: int, num_shards: int) -> bool:
    return ((task_id * trials_per_task + episode_idx) % num_shards) == shard_rank


def write_row(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def load_state_dict(path: str):
    try:
        return torch.load(path, weights_only=True, map_location="cpu")
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root)
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))

    from experiments.robot.libero.libero_utils import (
        get_libero_dummy_action,
        get_libero_env,
        get_libero_image,
        quat2axisangle,
    )
    from experiments.robot.libero.run_libero_eval import ActionDecoder
    from experiments.robot.openvla_utils import get_processor
    from experiments.robot.robot_utils import (
        get_image_resize_size,
        get_latent_action,
        get_model,
        invert_gripper_action,
        normalize_gripper_action,
        set_seed_everywhere,
    )

    log_path = Path(args.jsonl_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = SimpleNamespace(
        model_family="openvla",
        pretrained_checkpoint=args.pretrained_checkpoint,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        action_decoder_path=args.action_decoder_path,
        center_crop=args.center_crop,
        save_video=False,
        task_suite_name=args.task_suite_name,
        num_steps_wait=args.num_steps_wait,
        num_trials_per_task=args.num_trials_per_task,
        window_size=args.window_size,
        seed=args.seed,
        unnorm_key=args.task_suite_name,
    )

    set_seed_everywhere(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    action_decoder = ActionDecoder(cfg.window_size)
    action_decoder.net.load_state_dict(load_state_dict(cfg.action_decoder_path))
    action_decoder.eval().to(device)

    model = get_model(cfg)
    if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
        cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
    if cfg.unnorm_key not in model.norm_stats:
        raise KeyError(f"Action un-norm key {cfg.unnorm_key} not found in model norm_stats")
    processor = get_processor(cfg)
    resize_size = get_image_resize_size(cfg)
    latent_action_detokenize = [f"<ACT_{i}>" for i in range(32)]

    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    max_steps = MAX_STEPS[cfg.task_suite_name]
    total_planned = task_suite.n_tasks * cfg.num_trials_per_task
    print(
        f"Evaluating {args.model_name}: shard {args.shard_rank}/{args.num_shards}, "
        f"{total_planned} total planned episodes",
        flush=True,
    )

    for task_id in tqdm.tqdm(range(task_suite.n_tasks), desc="tasks"):
        selected = [
            episode_idx
            for episode_idx in range(cfg.num_trials_per_task)
            if should_run(task_id, episode_idx, cfg.num_trials_per_task, args.shard_rank, args.num_shards)
        ]
        if not selected:
            continue

        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256)

        try:
            for episode_idx in tqdm.tqdm(selected, desc=f"task {task_id}", leave=False):
                start_time = time.time()
                success = False
                error = None
                steps = 0
                try:
                    env.reset()
                    action_decoder.reset()
                    prev_hist_action = [""]
                    action_queue = deque()
                    obs = env.set_init_state(initial_states[episode_idx])

                    for t in range(max_steps + cfg.num_steps_wait):
                        steps = t + 1
                        if t < cfg.num_steps_wait:
                            obs, _reward, done, _info = env.step(get_libero_dummy_action(cfg.model_family))
                            continue

                        img = get_libero_image(obs, resize_size)
                        observation = {
                            "full_image": img,
                            "state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                        }

                        latent_action, visual_embed, generated_ids = get_latent_action(
                            cfg,
                            model,
                            observation,
                            task_description,
                            processor=processor,
                            hist_action=prev_hist_action[-1],
                        )

                        hist_action = ""
                        for latent_action_ids in generated_ids[0]:
                            token_idx = latent_action_ids.item() - 32001
                            if 0 <= token_idx < len(latent_action_detokenize):
                                hist_action += latent_action_detokenize[token_idx]
                        prev_hist_action.append(hist_action)

                        action_norm_stats = model.get_action_stats(cfg.unnorm_key)
                        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
                        action_high = np.array(action_norm_stats["q99"])
                        action_low = np.array(action_norm_stats["q01"])

                        action = action_decoder(latent_action, visual_embed, mask, action_low, action_high)
                        action = normalize_gripper_action(action, binarize=True)
                        action = invert_gripper_action(action)
                        obs, _reward, done, _info = env.step(action.tolist())
                        if done:
                            success = True
                            break
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"

                row = {
                    "model": args.model_name,
                    "task_suite": cfg.task_suite_name,
                    "task_id": task_id,
                    "task_name": task_description,
                    "episode_idx": episode_idx,
                    "global_episode_idx": task_id * cfg.num_trials_per_task + episode_idx,
                    "success": bool(success),
                    "seed": cfg.seed,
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
