"""Run one expert episode of a RoboTwin task and save camera snapshots after every expert move.

Use it to check a new task's scene and expert before a long collection. Run from the RoboTwin
directory in the RoboTwin conda env (collect.sh copies repository tasks into RoboTwin first):

  conda run -n RoboTwin python <6dofvla>/scripts/robotwin/preview_task.py \
      pick_medicine_shelf pick_medicine_shelf_panthera_single_30hz --seed 0 --out /tmp/preview

Writes <out>/seed<N>/<step>_<camera>.png and prints the plan result and check_success().
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append("./")
sys.path.append("./script")
from collect_data import prepare_task_and_args  # noqa: E402


def save_views(env, out, tag):
    obs = env.get_obs()
    for cam in ("head_camera", "left_camera", "wrist_camera"):
        if cam in obs["observation"] and "rgb" in obs["observation"][cam]:
            Image.fromarray(np.asarray(obs["observation"][cam]["rgb"])).save(out / f"{tag}_{cam}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_name")
    ap.add_argument("task_config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="preview")
    ap.add_argument("--actors", nargs="*", default=[], help="task attributes whose final position to print")
    args_cli = ap.parse_args()

    env, args = prepare_task_and_args(args_cli.task_name, args_cli.task_config)
    args["need_plan"] = True
    args["save_data"] = False
    out = Path(args_cli.out) / f"seed{args_cli.seed}"
    out.mkdir(parents=True, exist_ok=True)

    env.setup_demo(now_ep_num=0, seed=args_cli.seed, **args)
    save_views(env, out, "00_start")

    original_move = env.move
    counter = {"n": 0}

    def move_and_snap(*actions, **kw):
        result = original_move(*actions, **kw)
        counter["n"] += 1
        save_views(env, out, f"{counter['n']:02d}_move")
        ee = env.robot.get_left_ee_pose()
        poses = {n: np.round(getattr(env, n).get_pose().p, 3).tolist() for n in args_cli.actors if hasattr(env, n)}
        print(f"move {counter['n']:2d}: plan_success={env.plan_success} ee={np.round(ee[:3], 3).tolist()} {poses}")
        return result

    env.move = move_and_snap
    info = None
    try:
        info = env.play_once()
    finally:
        print("plan_success:", env.plan_success)
        print("check_success:", env.check_success() if env.plan_success else None)
        print("info:", info["info"] if info else None)
        for name in args_cli.actors:
            actor = getattr(env, name, None)
            if actor is not None:
                print(f"{name} pose:", np.round(actor.get_pose().p, 3).tolist())
        env.close_env()
    print("snapshots in", out)


if __name__ == "__main__":
    main()
