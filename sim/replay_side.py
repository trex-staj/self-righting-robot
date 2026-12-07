"""Start the sim robot lying the way the real one lay (up vector in body frame), joints at
neutral, let it settle, then run a policy and print how 'up' evolves. --flip j flips a
servo's direction (real joint = -command) to test a sign hypothesis."""
import argparse, math
import numpy as np, mujoco
import policy_np
from common import Q_MAX, GYRO_OBS_SCALE

p = argparse.ArgumentParser()
p.add_argument("--run", default="v4_simultaneous")
p.add_argument("--up", type=float, nargs=3, required=True)
p.add_argument("--flip", type=int, nargs="*", default=[])
p.add_argument("--tau", type=float, default=0.12)
p.add_argument("--slew", type=float, default=0, help="firmware target slew limit, deg/s (0 = none)")
p.add_argument("--quiet", action="store_true")
p.add_argument("--q0", type=float, nargs=2, default=[0, 0], help="joint targets (rad) held while settling")
p.add_argument("--yaw180", action="store_true", help="robot frame is the sim frame turned 180 deg: the IMU reports x,y negated")
a = p.parse_args()
P = policy_np.load(f"runs/{a.run}/params.pkl")
m = mujoco.MjModel.from_xml_path("robot.xml"); d = mujoco.MjData(m)
u = np.array(a.up) / np.linalg.norm(a.up)
# body->world rotation that turns the body vector u onto world up: then up_body == u
ax = np.cross(u, [0, 0, 1.0]); s_ = np.linalg.norm(ax); ang = math.atan2(s_, u[2])
ax = ax / s_ if s_ > 1e-9 else np.array([1.0, 0, 0])
d.qpos[2] = 0.08
d.qpos[3:7] = [math.cos(ang / 2), *(math.sin(ang / 2) * ax)]
jq = [m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]
jd = [m.joint("j1").dofadr[0], m.joint("j2").dofadr[0]]
sign = np.array([-1.0 if j in a.flip else 1.0 for j in (1, 2)])
def servo(tgt):
    q = d.qpos[jq]; qd = d.qvel[jd]
    return np.clip(3.0 * (tgt - q) - 0.005 * qd, -a.tau, a.tau)
def up_body():
    R = d.xmat[1].reshape(3, 3); return R.T @ np.array([0, 0, 1.0])
for _ in range(1000):                           # 2 s settle, servos at neutral
    d.ctrl[:] = servo(np.array(a.q0)); mujoco.mj_step(m, d)
print("settled up", np.round(up_body(), 2))
ap = np.array(a.q0) / Q_MAX; ap2 = ap.copy(); cmd = np.array(a.q0); t_up = None
for k in range(150):                            # 3 s at 50 Hz
    w = d.qvel[3:6]
    ub, wb = up_body(), w.copy()
    if a.yaw180: ub[:2] *= -1; wb[:2] *= -1
    o = np.concatenate([ub, wb * GYRO_OBS_SCALE, ap, ap2]).astype(np.float32)
    act = np.asarray(policy_np.forward(P, o)).ravel()
    tgt = 0.5 * (act + ap) * Q_MAX                 # firmware: average of the last two actions
    if a.slew > 0:
        step = math.radians(a.slew) / 50
        cmd = cmd + np.clip(tgt - cmd, -step, step)
    else:
        cmd = tgt
    for _ in range(10):
        d.ctrl[:] = servo(sign * cmd); mujoco.mj_step(m, d)
    if t_up is None and up_body()[2] > 0.95: t_up = 0.02 * (k + 1)
    ap2, ap = ap, act
    if not a.quiet and (k % 10 == 0 or k == 149):
        print(f"t {0.02*(k+1):4.2f}s up {np.round(up_body(),2)} act {np.round(act,2)} q {np.round(d.qpos[jq],2)}")

print(f"RESULT slew {a.slew:.0f} up {a.up} -> " + (f"stood up at {t_up:.2f} s" if t_up else "did NOT stand up in 3 s"))
