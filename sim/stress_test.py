"""Weak-servo stress test: fraction of episodes standing (base and arm up) after 6 s,
split by the side the robot lies on when the policy starts. Fixed servo torque.
Usage: python stress_test.py RUN_OR_PKL [...] [--tau 0.08]"""
import argparse, os
import jax, jax.numpy as jnp
import mjx_env, policy_np

p = argparse.ArgumentParser()
p.add_argument("pkls", nargs="+")
p.add_argument("--tau", type=float, nargs="+", default=[0.08, 0.12])
p.add_argument("--envs", type=int, default=1024)
a = p.parse_args()
env = mjx_env.SelfRightMJX(push=False)
STEPS = env.settle_steps + 300                     # 0.8 s settle + 6 s
step = jax.vmap(env.step)

for path in a.pkls:
    P = policy_np.load(path)
    W = [jnp.asarray(w) for w in P["W"]]; B = [jnp.asarray(b) for b in P["B"]]
    mu, isd = jnp.asarray(P["mean"]), jnp.asarray(P["inv_std"])
    def pol(o):
        x = (o - mu) * isd
        for i, (w, b) in enumerate(zip(W, B)):
            x = x @ w.T + b
            if i < len(W) - 1: x = jnp.tanh(x)
        return jnp.tanh(x)
    for tau in a.tau:
        @jax.jit
        def run(key):
            s = jax.vmap(env.reset)(jax.random.split(key, a.envs))
            s = s.replace(info={**s.info, "p": {**s.info["p"], "tau_max": jnp.full((a.envs, 2), tau)}})
            def f(s, t):
                s = step(s, jax.vmap(pol)(s.obs))
                up = s.pipeline_state.xmat[:, env.base_id, 2, :]   # world z in base frame
                return s, up
            s, ups = jax.lax.scan(f, s, jnp.arange(STEPS))
            side = ups[env.settle_steps - 1]                   # lying pose when policy starts
            ok = (s.metrics["up"] > 0.95) & (s.metrics["arm_up"] > 0.95)
            return side, ok
        side, ok = run(jax.random.PRNGKey(7))
        lying = side[:, 2] < 0.7
        def frac(m): return float(ok[m].mean()) if int(m.sum()) else float("nan"), int(m.sum())
        r = {"all lying": frac(lying), "+Y side": frac(lying & (side[:, 1] > 0.5)),
             "-Y side": frac(lying & (side[:, 1] < -0.5)), "upside down": frac(side[:, 2] < -0.7)}
        print(f"{os.path.basename(os.path.dirname(os.path.dirname(path)))+'/'+os.path.basename(path):40s} tau {tau:.2f}: " +
              "  ".join(f"{k} {v[0]*100:5.1f}% (n={v[1]})" for k, v in r.items()), flush=True)
