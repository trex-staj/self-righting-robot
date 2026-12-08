"""Place the StackForce SelfRising-90S parts in assembly coordinates for MuJoCo.

Sources (cad/stackforce/, GPL-3.0-only, see cad/stackforce/COPYING):
  stl/01-base.stl, stl/03-middle-link.stl  - already in assembly coordinates
  stl/02-bottom-cover.stl                  - print pose -> rotate -90 deg about X, under the base
  stl/04-upper-link.stl                    - drawn on the lower servo's frame -> moved onto the
                                             upper servo: rotate +90 deg about Z, + (-0.05, -2.42, 41)
  servo_ref/servo_{lower,upper}.stl        - MG90S reference bodies from the assembled STEP

Joint axes measured on the assembled STEP (shaft cylinders, mm):
  J1: lower servo shaft, axis -X, through (y=0, z=25.925)
  J2: upper servo shaft, axis -Y, through (x=-0.05, z=66.925)
Writes binary STLs (mm) to sim/meshes/."""
import os
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "cad", "stackforce")
OUT = os.path.join(ROOT, "sim", "meshes")
# current design: the user's "SelfStanding" v3 parts (80 x 80 base, 13.5 mm electronics
# tray, upper link +13 mm, closed sides since 2026-12-08); servo references still from the
# StackForce assembly
V3 = os.path.join(ROOT, "cad", "selfstanding_v3", "stl")


def load(p):
    b = open(p, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50],
                      dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(np.float64)


def save(p, tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tris
    with open(p, "wb") as f:
        f.write(b"selfright mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def volume(t):
    return np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = {}
    parts["base"] = load(os.path.join(V3, "01-base.STL"))
    c = load(os.path.join(V3, "02-bottom-cover.STL"))
    # v3 cover is a 13.5 mm tray printed floor down (floor y 0..2.5, rim at y 13.5):
    # rim against the plate bottom (z=0), floor at the bottom
    parts["cover"] = np.stack([c[..., 0], -c[..., 2], c[..., 1] - 13.5], axis=-1)
    parts["middle"] = load(os.path.join(V3, "03-middle-link.STL"))
    # closed-side upper link (cad/selfstanding_v3/upper_link_panel.py), same frame as 04-upper-link.STL
    u = load(os.path.join(V3, "04-upper-link-closed.stl"))
    parts["upper"] = np.stack([-u[..., 1] - 0.05, u[..., 0] - 2.42, u[..., 2] + 41.0], axis=-1)
    parts["servo_lower"] = load(os.path.join(SRC, "servo_ref", "servo_lower.stl"))
    parts["servo_upper"] = load(os.path.join(SRC, "servo_ref", "servo_upper.stl"))
    for name, t in parts.items():
        if volume(t) < 0:                       # keep outward normals after mirroring
            t = t[:, ::-1]
        save(os.path.join(OUT, name + ".stl"), t)
        v = t.reshape(-1, 3)
        print(f"{name:12s} vol {abs(volume(t)):8.0f} mm3  min {np.round(v.min(0), 2)}  max {np.round(v.max(0), 2)}")


if __name__ == "__main__":
    main()
