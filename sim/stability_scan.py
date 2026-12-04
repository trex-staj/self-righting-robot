"""Stress test for the MJX model: counts NaN resets and 'energy injection' (base above
30 cm: the robot is dropped from 20 cm and cannot jump). Runs a trained policy.
Usage: JAX_PLATFORMS=cpu python stability_scan.py [--envs 2048] [--steps 400]
       [--integrator implicitfast|euler] [--solref 0.01]"""
import argparse
import os

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

import mjx_env
import policy_np

p = argparse.ArgumentParser()
p.add_argument("--run", default="mjx_selfright")
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--integrator", default=None, help="override: implicitfast | euler")
p.add_argument("--solref", type=float, default=None, help="override contact time constant")
a = p.parse_args()

env = mjx_env.SelfRightMJX()
if a.integrator or a.solref:
    mj = env.mj_model
    if a.integrator:
        mj.opt.integrator = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                             "euler": mujoco.mjtIntegrator.mjINT_EULER}[a.integrator]
    if a.solref:
        mj.geom_solref[:, 0] = a.solref
    env.sys = mjx.put_model(mj)

P = policy_np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.run, "params.pkl"))
W = [jnp.asarray(w) for w in P["W"]]; B = [jnp.asarray(b) for b in P["B"]]
mu, isd = jnp.asarray(P["mean"]), jnp.asarray(P["inv_std"])


def pol(o):
    x = (o - mu) * isd
    for i, (w, b) in enumerate(zip(W, B)):
        x = x @ w.T + b
        if i < len(W) - 1:
            x = jnp.tanh(x)
    return jnp.tanh(x)


step = jax.vmap(lambda s: env.step(s, pol(s.obs)))


@jax.jit
def run(s):
    def f(s, _):
        s = step(s)
        high = (s.pipeline_state.qpos[:, 2] > 0.30).sum()
        return s, (s.metrics["nan_reset"].sum(), high, s.metrics["success"].mean())
    return jax.lax.scan(f, s, None, length=a.steps)


s = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(a.seed), a.envs))
_, (nans, high, succ) = run(s)
mj = env.mj_model
print(f"integrator {mujoco.mjtIntegrator(mj.opt.integrator).name}  solref {mj.geom_solref[0, 0]:.3f}:  "
      f"{int(nans.sum())} NaN resets, {int(high.sum())} env-steps above 30 cm, in {a.envs * a.steps} "
      f"env-steps;  success frac {float(succ.mean()):.3f}")
