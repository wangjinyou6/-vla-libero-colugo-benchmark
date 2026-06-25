#!/usr/bin/env python3
from pathlib import Path

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def main() -> None:
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict["libero_10"]()
    task = task_suite.get_task(0)
    initial_state = task_suite.get_task_init_states(0)[0]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    print("task", task.language)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    env.seed(7)
    env.reset()
    obs = env.set_init_state(initial_state)
    print("agentview", obs["agentview_image"].shape)
    _obs, reward, done, _info = env.step([0, 0, 0, 0, 0, 0, -1])
    print("step ok", reward, done)
    env.close()


if __name__ == "__main__":
    main()
