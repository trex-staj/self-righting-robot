"""Brax PPO params -> plain NumPy MLP (exactly what the firmware computes)."""
import os
import pickle

# Checkpoints may contain jax arrays; unpickling them must not start JAX on the GPU
# (it would grab most of the GPU memory). Tools that read checkpoints are CPU-only.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from common import ACT_DIM


def load(path):
    with open(path, "rb") as f:
        params = pickle.load(f)
    if isinstance(params, dict) and "params" in params and "step" in params:
        params = params["params"]          # checkpoint written by train_mjx.save_ckpt
    norm, pol = params[0], params[1]
    pol = pol["params"] if "params" in pol else pol
    layers = sorted(pol.keys(), key=lambda k: int(k.split("_")[-1]))
    W = [np.asarray(pol[k]["kernel"], np.float32).T for k in layers]   # (out, in)
    B = [np.asarray(pol[k]["bias"], np.float32) for k in layers]
    # final layer outputs [loc, scale]; only loc is needed for the deterministic action
    W[-1], B[-1] = W[-1][:ACT_DIM], B[-1][:ACT_DIM]
    mean = np.asarray(norm.mean, np.float32)
    std = np.asarray(norm.std, np.float32)
    return dict(mean=mean, inv_std=(1.0 / std).astype(np.float32), W=W, B=B)


def forward(P, obs):
    x = (np.asarray(obs, np.float32) - P["mean"]) * P["inv_std"]
    for i, (w, b) in enumerate(zip(P["W"], P["B"])):
        x = x @ w.T + b
        if i < len(P["W"]) - 1:
            x = np.tanh(x)
    return np.tanh(x)            # NormalTanh distribution: deterministic action = tanh(loc)
