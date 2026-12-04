"""Validate a GPU-trained policy in the CPU MuJoCo env (full servo/IMU model,
self-settling start) and optionally render an mp4.
Usage:  python evaluate.py --run mjx_selfright --episodes 100 --video demo.mp4"""
import argparse
import os
import subprocess

import numpy as np

import policy_np
from env import SelfRightEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="mjx_selfright")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--video", default=None)
    p.add_argument("--video_episodes", type=int, default=4)
    a = p.parse_args()
    run_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.run)
    P = policy_np.load(os.path.join(run_dir, "params.pkl"))

    env = SelfRightEnv()
    succ, t_up = [], []
    for ep in range(a.episodes):
        o, _ = env.reset(seed=10_000 + ep)
        env.push_at = -1                       # recovery from the random start only
        first = None
        for t in range(env.max_steps):
            o, r, te, tr, info = env.step(policy_np.forward(P, o))
            if info["success"] and first is None:
                first = t / 50.0
            if not info["success"]:
                first = None                   # time when it stood up for good
        succ.append(info["success"])
        if first is not None:
            t_up.append(first)
    print(f"success (upright + arm vertical at the end): {np.mean(succ) * 100:.1f}%  "
          f"median time to stand: {np.median(t_up) if t_up else float('nan'):.2f}s")

    if a.video:
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", "640x480", "-r", "50", "-i", "-", "-pix_fmt", "yuv420p", a.video],
                              stdin=subprocess.PIPE)
        for ep in range(a.video_episodes):
            o, _ = env.reset(seed=500 + ep)
            env.push_at = 150                  # knock it over at t = 3 s
            for t in range(env.max_steps):
                o, *_ = env.step(policy_np.forward(P, o))
                ff.stdin.write(env.render().tobytes())
        ff.stdin.close(); ff.wait()
        print("video:", a.video)


if __name__ == "__main__":
    main()
