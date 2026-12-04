"""GPU training with MJX + Brax PPO.
Usage:  python train_mjx.py --steps 50_000_000 --envs 2048
Writes runs/<name>/params.pkl (normaliser + policy + value params) and metrics.csv."""
import argparse
import functools
import os
import pickle
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_triton_gemm_any=true")

import jax  # noqa: E402
import numpy as np  # noqa: E402
from brax.envs.wrappers.training import EpisodeWrapper, VmapWrapper  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from brax.training.agents.ppo import train as ppo  # noqa: E402

from mjx_env import SelfRightMJX  # noqa: E402

def to_numpy(tree):
    """Plain numpy leaves: readers of the checkpoint never need JAX or a GPU."""
    return jax.tree.map(lambda x: np.asarray(x), jax.device_get(tree))


POLICY_HIDDEN = (64, 64)       # must stay small: runs on the ESP32-C3 (no FPU)
VALUE_HIDDEN = (128, 128)


def make_networks(obs_size, act_size, preprocess_observations_fn, **kw):
    return ppo_networks.make_ppo_networks(
        obs_size, act_size, preprocess_observations_fn=preprocess_observations_fn,
        policy_hidden_layer_sizes=POLICY_HIDDEN, value_hidden_layer_sizes=VALUE_HIDDEN,
        activation=jax.nn.tanh)


def wrap(env, episode_length, action_repeat=1, **_):
    # the env resets itself (new randomisation each episode), so no AutoResetWrapper;
    # EpisodeWrapper only marks done/truncation and keeps episode metrics
    return VmapWrapper(EpisodeWrapper(env, episode_length, action_repeat))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50_000_000)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--name", default="mjx_selfright")
    p.add_argument("--evals", type=int, default=20)
    a = p.parse_args()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.name)
    os.makedirs(out, exist_ok=True)
    print("devices:", jax.devices())

    env = SelfRightMJX()
    t0 = time.time()
    log = open(os.path.join(out, "metrics.csv"), "w")
    log.write("steps,seconds,reward,success,up,arm_up,nan_resets\n")

    def progress(step, m):
        dt = time.time() - t0
        r = float(m.get("eval/episode_reward", float("nan")))
        s = float(m.get("eval/episode_success", float("nan"))) / env.max_steps
        u = float(m.get("eval/episode_up", float("nan"))) / env.max_steps
        au = float(m.get("eval/episode_arm_up", float("nan"))) / env.max_steps
        nr = float(m.get("eval/episode_nan_reset", float("nan")))   # per episode, mean over envs
        print(f"{step:>11,d} steps  {dt:7.0f}s  reward {r:8.1f}  success-frac {s:5.2f}  "
              f"up {u:5.2f}  arm_up {au:5.2f}  nan {nr:.3f}", flush=True)
        log.write(f"{step},{dt:.0f},{r},{s},{u},{au},{nr}\n"); log.flush()

    def save_ckpt(step, _make_policy, params):
        # latest policy for watch.py (written atomically) + one file per eval
        blob = pickle.dumps({"step": int(step), "params": to_numpy(params)})
        os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
        open(os.path.join(out, "ckpt", f"{int(step):010d}.pkl"), "wb").write(blob)
        tmp = os.path.join(out, "latest.pkl.tmp")
        open(tmp, "wb").write(blob)
        os.replace(tmp, os.path.join(out, "latest.pkl"))

    make_inference_fn, params, _ = ppo.train(
        environment=env, wrap_env_fn=wrap,
        num_timesteps=a.steps, num_envs=a.envs, episode_length=env.max_steps,
        num_evals=a.evals, num_eval_envs=128,
        unroll_length=20, batch_size=256, num_minibatches=32, num_updates_per_batch=4,
        learning_rate=3e-4, entropy_cost=1e-3, discounting=0.99, gae_lambda=0.95,
        clipping_epsilon=0.2, reward_scaling=1.0, max_grad_norm=1.0,
        normalize_observations=True, network_factory=make_networks,
        progress_fn=progress, policy_params_fn=save_ckpt, seed=0)

    with open(os.path.join(out, "params.pkl"), "wb") as f:
        pickle.dump(to_numpy(params), f)
    print("saved", os.path.join(out, "params.pkl"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
