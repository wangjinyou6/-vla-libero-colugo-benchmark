#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import tqdm
from libero.libero import benchmark


def assert_custom_transformers_for_oft() -> None:
    """OpenVLA-OFT relies on its custom Transformers fork for non-causal Llama SDPA attention."""
    if os.environ.get("OPENVLA_OFT_REQUIRE_CUSTOM_TRANSFORMERS", "1") != "1":
        return

    import inspect
    from transformers.models.llama import modeling_llama

    source = inspect.getsource(modeling_llama.LlamaSdpaAttention.forward)
    if "NOTE (Moo Jin)" not in source or "is_causal=False" not in source:
        raise RuntimeError(
            "OpenVLA-OFT is not using the custom transformers-openvla-oft fork. "
            "Prepend its src directory to PYTHONPATH before evaluating this model."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.environ.get("OPENVLA_OFT_ROOT", "/root/autodl-tmp/openvla-oft"))
    parser.add_argument("--model-name", default="openvla-oft")
    parser.add_argument("--pretrained-checkpoint", required=True)
    parser.add_argument("--task-suite-name", default="libero_10")
    parser.add_argument("--num-trials-per-task", type=int, default=50)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--jsonl-log", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--center-crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-open-loop-steps", type=int, default=8)
    parser.add_argument("--env-img-res", type=int, default=256)
    parser.add_argument("--num-images-in-input", type=int, default=2)
    parser.add_argument("--use-proprio", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-l1-regression", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-diffusion", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-film", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--num-diffusion-steps-train", type=int, default=50)
    parser.add_argument("--num-diffusion-steps-inference", type=int, default=50)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    return parser.parse_args()


def should_run(task_id: int, episode_idx: int, trials_per_task: int, shard_rank: int, num_shards: int) -> bool:
    return ((task_id * trials_per_task + episode_idx) % num_shards) == shard_rank


def write_row(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root)
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    assert_custom_transformers_for_oft()

    from experiments.robot.libero.run_libero_eval import (
        TASK_MAX_STEPS,
        initialize_model,
        run_episode,
    )
    from experiments.robot.robot_utils import get_image_resize_size, set_seed_everywhere

    log_path = Path(args.jsonl_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = SimpleNamespace(
        model_family="openvla",
        pretrained_checkpoint=args.pretrained_checkpoint,
        use_l1_regression=args.use_l1_regression,
        use_diffusion=args.use_diffusion,
        num_diffusion_steps_train=args.num_diffusion_steps_train,
        num_diffusion_steps_inference=args.num_diffusion_steps_inference,
        use_film=args.use_film,
        num_images_in_input=args.num_images_in_input,
        use_proprio=args.use_proprio,
        center_crop=args.center_crop,
        num_open_loop_steps=args.num_open_loop_steps,
        lora_rank=args.lora_rank,
        unnorm_key=args.task_suite_name,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        task_suite_name=args.task_suite_name,
        num_steps_wait=args.num_steps_wait,
        num_trials_per_task=args.num_trials_per_task,
        initial_states_path="DEFAULT",
        env_img_res=args.env_img_res,
        run_id_note=None,
        local_log_dir=str(log_path.parent),
        use_wandb=False,
        seed=args.seed,
    )

    set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    resize_size = get_image_resize_size(cfg)

    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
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

        from experiments.robot.libero.libero_utils import get_libero_env

        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)

        try:
            for episode_idx in tqdm.tqdm(selected, desc=f"task {task_id}", leave=False):
                start_time = time.time()
                success = False
                error = None
                try:
                    success, replay_images = run_episode(
                        cfg,
                        env,
                        task_description,
                        model,
                        resize_size,
                        processor,
                        action_head,
                        proprio_projector,
                        noisy_action_projector,
                        initial_states[episode_idx],
                        log_file=None,
                    )
                    num_steps = len(replay_images) + cfg.num_steps_wait
                except Exception as exc:
                    num_steps = 0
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
                    "num_steps": num_steps,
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
