"""Find MJX NaN blow-ups on the GPU and dump the state just before one.
Usage: python debug_nan.py [--run mjx_selfright] [--envs 2048] [--steps 400] [--seed 3]"""
import argparse
import os
import pickle

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import policy_np  # noqa: E402
from mjx_env import SUBSTEPS, SelfRightMJX  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="mjx_selfright")
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--max_events", type=int, default=3)
a = p.parse_args()

P = policy_np.load(os.path.join(os.path.dirname(__file__), "runs", a.run, "params.pkl"))
W = [jnp.asarray(w) for w in P["W"]]; B = [jnp.asarray(b) for b in P["B"]]
mu, isd = jnp.asarray(P["mean"]), jnp.asarray(P["inv_std"])


def pol(o):
    x = (o - mu) * isd
    for i, (w, b) in enumerate(zip(W, B)):
        x = x @ w.T + b
        if i < len(W) - 1:
            x = jnp.tanh(x)
    return jnp.tanh(x)


env = SelfRightMJX()
reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(lambda s: env.step(s, pol(s.obs))))
s = reset(jax.random.split(jax.random.PRNGKey(a.seed), a.envs))
events = []
for t in range(a.steps):
    prev = s
    s = step(s)
    bad = np.asarray(s.metrics["nan_reset"]) > 0
    for j in np.where(bad)[0]:
        events.append((t, int(j), jax.tree.map(lambda x: np.asarray(x[j]), prev)))
    if len(events) >= a.max_events:
        break
print(f"{len(events)} NaN events in {(t + 1) * a.envs} env-steps")

for t, j, st in events:
    d, info = st.pipeline_state, st.info
    print(f"\n-- step {t}, env {j}, episode t {int(info['t'])}")
    print("   base pos", np.round(d.qpos[:3], 4), " quat", np.round(d.qpos[3:7], 3),
          " joints", np.round(d.qpos[7:9], 3))
    print("   qvel", np.round(d.qvel, 2))
    print("   push_left", int(info["push_left"]), " latency", int(info["p"]["latency"]),
          " tau_max", np.round(info["p"]["tau_max"], 3), " friction", round(float(info["p"]["friction"]), 2))
    # replay this env substep by substep and report where it breaks
    one = jax.tree.map(lambda x: jnp.asarray(x)[None], st)
    model = env._model(jax.tree.map(lambda x: jnp.asarray(x), st.info["p"]))
    target = jnp.asarray(pol(jnp.asarray(st.obs))) * 1.3962634
    carry = (jax.tree.map(jnp.asarray, d), jnp.asarray(info["buf"]), jnp.asarray(info["ahrs"]),
             jnp.asarray(info["v_prev"]), jnp.asarray(info["acc_f"]), jnp.asarray(info["gyr_f"]),
             jnp.asarray(info["push_left"]), jnp.asarray(info["wrench"]), jnp.zeros(()))
    sub = jax.jit(lambda c, k: env._substep(c, k, model, jax.tree.map(jnp.asarray, info["p"]), target)[0])
    keys = jax.random.split(jax.random.split(jnp.asarray(info["rng"]), 3)[1], SUBSTEPS)
    for k in range(SUBSTEPS):
        carry = sub(carry, keys[k])
        dd = carry[0]
        finite = bool(jnp.isfinite(dd.qpos).all() & jnp.isfinite(dd.qvel).all())
        print(f"   substep {k}: max|qvel| {float(jnp.abs(dd.qvel).max()):10.3g}  "
              f"ncon {int((dd._impl.contact.dist < 0).sum()) if hasattr(dd, '_impl') else -1}  finite {finite}")
        if not finite:
            break
with open("nan_events.pkl", "wb") as f:
    pickle.dump([(t, j, jax.device_get(st)) for t, j, st in events], f)
