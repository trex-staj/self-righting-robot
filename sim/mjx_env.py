"""GPU (MJX/JAX) version of env.py for fast PPO training with Brax.

Same robot, observation, action, reward and servo/IMU model as env.py, written
in JAX so thousands of copies run in parallel on the GPU. Differences:
  * episodes start from a 20 cm drop in a random orientation; for the first SETTLE_S the
    servos hold neutral and the policy's actions are ignored, as on the robot, whose
    firmware only starts the policy once it has fallen and lain still for 0.5 s
    (stand -> fall -> wait -> rise); the action history is zero when the policy starts;
    the Mahony filter is initialised from the true attitude, as it would be on a
    robot that has been running for a while;
  * the accelerometer is the finite-differenced IMU-site velocity (MJX has no
    accelerometer sensor), low-passed like the MPU6050 DLPF;
  * the environment resets itself at the end of an episode (per-episode domain
    randomisation lives in state.info).
"""
import math
import os

import jax
import jax.numpy as jnp
import mujoco
from brax.envs.base import Env, State
from mujoco import mjx

from common import (ACT_DIM, CONTROL_HZ, GYRO_OBS_SCALE, MAHONY_KP, OBS_DIM,
                    PHYSICS_HZ, Q_MAX, SUBSTEPS)

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot.xml")
DT = 1.0 / PHYSICS_HZ
MAX_LAT = 12                                   # max servo latency in substeps
SETTLE_S = 0.8                                 # neutral hold before the policy acts
DLPF_ALPHA = DT / (DT + 1.0 / (2 * math.pi * 44.0))   # MPU6050 DLPF 44 Hz
G = 9.81


# ---------------------------------------------------------------- math utils
def quat_to_mat(q):
    w, x, y, z = q
    return jnp.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    # robust enough for rotation matrices built from quaternions
    w = jnp.sqrt(jnp.maximum(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = jnp.sqrt(jnp.maximum(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = jnp.sqrt(jnp.maximum(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = jnp.sqrt(jnp.maximum(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = jnp.copysign(x, R[2, 1] - R[1, 2])
    y = jnp.copysign(y, R[0, 2] - R[2, 0])
    z = jnp.copysign(z, R[1, 0] - R[0, 1])
    q = jnp.array([w, x, y, z])
    return q / jnp.linalg.norm(q)


def axang_quat(v):
    a = jnp.linalg.norm(v) + 1e-12
    return jnp.concatenate([jnp.array([jnp.cos(a / 2)]), jnp.sin(a / 2) * v / a])


def rand_quat(key):
    u1, u2, u3 = jax.random.uniform(key, (3,))
    return jnp.array([jnp.sqrt(1 - u1) * jnp.sin(2 * jnp.pi * u2),
                      jnp.sqrt(1 - u1) * jnp.cos(2 * jnp.pi * u2),
                      jnp.sqrt(u1) * jnp.sin(2 * jnp.pi * u3),
                      jnp.sqrt(u1) * jnp.cos(2 * jnp.pi * u3)])


def mahony_update(q, g, a, dt, kp=MAHONY_KP):
    """Same as common.Mahony.update (ki = 0)."""
    q0, q1, q2, q3 = q
    n = jnp.linalg.norm(a)
    an = a / jnp.maximum(n, 1e-6)
    vx = 2.0 * (q1 * q3 - q0 * q2)
    vy = 2.0 * (q0 * q1 + q2 * q3)
    vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
    e = jnp.array([an[1] * vz - an[2] * vy, an[2] * vx - an[0] * vz, an[0] * vy - an[1] * vx])
    g = g + jnp.where(n > 1e-6, kp * e, 0.0)
    gx, gy, gz = g * 0.5 * dt
    qn = jnp.array([q0 - q1 * gx - q2 * gy - q3 * gz,
                    q1 + q0 * gx + q2 * gz - q3 * gy,
                    q2 + q0 * gy - q1 * gz + q3 * gx,
                    q3 + q0 * gz + q1 * gy - q2 * gx])
    return qn / jnp.linalg.norm(qn)


def up_body(q):
    q0, q1, q2, q3 = q
    return jnp.array([2.0 * (q1 * q3 - q0 * q2), 2.0 * (q0 * q1 + q2 * q3),
                      q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3])


# ----------------------------------------------------------------------- env
class SelfRightMJX(Env):
    def __init__(self, episode_s=8.0, randomize=True, push=True):
        mj = mujoco.MjModel.from_xml_path(XML)
        # implicitfast like the CPU model: explicit Euler is unstable for a fast-spinning
        # free body (energy grows each step) and caused rare NaN blow-ups
        mj.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        mj.opt.iterations = 4
        mj.opt.ls_iterations = 8
        self.mj_model = mj
        self.sys = mjx.put_model(mj)
        self.randomize, self.push = randomize, push
        self.max_steps = int(episode_s * CONTROL_HZ)

        self.base_id = mj.body("base").id
        self.arm_id = mj.body("arm").id
        self.jq = jnp.array([mj.joint("j1").qposadr[0], mj.joint("j2").qposadr[0]])
        self.jd = jnp.array([mj.joint("j1").dofadr[0], mj.joint("j2").dofadr[0]])
        self.imu_pos = jnp.array(mj.site("imu").pos)
        self.nom_mass = jnp.array(mj.body_mass)
        self.nom_inertia = jnp.array(mj.body_inertia)
        self.nom_ipos = jnp.array(mj.body_ipos)
        self.settle_steps = int(SETTLE_S * CONTROL_HZ)
        self.nom_damp = jnp.array(mj.dof_damping)
        self.nom_floss = jnp.array(mj.dof_frictionloss)
        self.nom_fric = jnp.array(mj.geom_friction)

    @property
    def observation_size(self):
        return OBS_DIM

    @property
    def action_size(self):
        return ACT_DIM

    @property
    def backend(self):
        return "mjx"

    # -------------------------------------------------------------- params
    def _sample_params(self, key):
        ks = jax.random.split(key, 16)
        R = 1.0 if self.randomize else 0.0

        def U(k, lo, hi, nom, shape=()):
            return nom + R * (jax.random.uniform(k, shape, minval=lo, maxval=hi) - nom)

        tilt = R * jax.random.normal(ks[13], (3,)) * math.radians(2.0)
        return dict(
            mass_scale=U(ks[0], 0.85, 1.2, 1.0, (self.mj_model.nbody,)),
            friction=U(ks[1], 0.4, 1.2, 0.8),
            damp_scale=U(ks[2], 0.5, 2.0, 1.0),
            floss_scale=U(ks[3], 0.5, 2.0, 1.0),
            # MG90S (2.2 kg.cm at 6 V, ~1.8 at 4.8 V) on the real v3 robot (110 g) stalled pushing
            # up from one side: train down to
            # weaker servos (low battery, boost converter sag) so it learns moves that still work
            tau_max=U(ks[4], 0.06, 0.18, 0.12, (2,)),
            w_max=U(ks[5], 6.0, 11.0, 9.0, (2,)),
            kp=U(ks[6], 1.5, 5.0, 3.0, (2,)),
            kd=U(ks[7], 0.002, 0.01, 0.005, (2,)),
            deadband=U(ks[8], 0.0, 0.03, 0.015, (2,)),
            q_offset=U(ks[9], -0.05, 0.05, 0.0, (2,)),
            latency=jnp.where(self.randomize, jax.random.randint(ks[10], (), 0, MAX_LAT + 1), 5),
            gyro_noise=U(ks[11], 0.01, 0.06, 0.03),
            gyro_bias=R * jax.random.uniform(ks[12], (3,), minval=-0.03, maxval=0.03),
            acc_noise=U(ks[14], 0.05, 0.4, 0.2),
            imu_rot=quat_to_mat(axang_quat(tilt)),
            # electronics not weighed or placed yet: move the base's centre of mass
            com_shift=R * jax.random.uniform(ks[15], (3,), minval=-1.0, maxval=1.0)
            * jnp.array([0.004, 0.004, 0.002]),
        )

    def _model(self, p):
        return self.sys.replace(
            body_mass=self.nom_mass * p["mass_scale"],
            body_inertia=self.nom_inertia * p["mass_scale"][:, None],
            body_ipos=self.nom_ipos.at[self.base_id].add(p["com_shift"]),
            geom_friction=self.nom_fric.at[:, 0].set(p["friction"]),
            dof_damping=self.nom_damp * p["damp_scale"],
            dof_frictionloss=self.nom_floss * p["floss_scale"])

    # ------------------------------------------------------------ physics
    def _imu_site_vel(self, d):
        R = quat_to_mat(d.qpos[3:7])
        w = d.qvel[3:6]                     # body-frame angular velocity
        return d.qvel[0:3] + R @ jnp.cross(w, self.imu_pos), w, R

    def _servo_torque(self, d, tgt, p):
        q = d.qpos[self.jq]
        qd = d.qvel[self.jd]
        err = tgt + p["q_offset"] - q
        err = jnp.where(jnp.abs(err) < p["deadband"], 0.0, err)
        t = p["kp"] * err - p["kd"] * qd
        avail = jnp.where(t * qd > 0, p["tau_max"] * jnp.maximum(0.0, 1.0 - jnp.abs(qd) / p["w_max"]),
                          p["tau_max"])
        return jnp.clip(t, -avail, avail)

    def _substep(self, carry, key, model, p, target):
        d, buf, ahrs, v_prev, acc_f, gyr_f, push_left, wrench, tau_sq = carry
        buf = jnp.concatenate([buf[1:], target[None]], axis=0)       # newest at the end
        tgt = buf[MAX_LAT - p["latency"]]
        tau = self._servo_torque(d, tgt, p)
        xfrc = jnp.zeros((model.nbody, 6)).at[self.base_id].set(jnp.where(push_left > 0, wrench, 0.0))
        d = d.replace(ctrl=tau, xfrc_applied=xfrc)
        d = mjx.step(model, d)

        v, w, R = self._imu_site_vel(d)
        acc_world = (v - v_prev) / DT + jnp.array([0.0, 0.0, G])
        k1, k2 = jax.random.split(key)
        acc = p["imu_rot"] @ (R.T @ acc_world) + p["acc_noise"] * jax.random.normal(k1, (3,))
        gyr = p["imu_rot"] @ w + p["gyro_bias"] + p["gyro_noise"] * jax.random.normal(k2, (3,))
        acc_f = acc_f + DLPF_ALPHA * (acc - acc_f)
        gyr_f = gyr_f + DLPF_ALPHA * (gyr - gyr_f)
        ahrs = mahony_update(ahrs, gyr_f, acc_f, DT)
        tau_sq = tau_sq + jnp.sum((tau / p["tau_max"]) ** 2)
        return (d, buf, ahrs, v, acc_f, gyr_f, push_left - 1, wrench, tau_sq), None

    # ----------------------------------------------------------- episodes
    def _new_episode(self, key):
        k_par, k_q, k_up, k_a, k_push, k_pt, k_pw, k_next = jax.random.split(key, 8)
        p = self._sample_params(k_par)
        model = self._model(p)
        quat = jnp.where(jax.random.uniform(k_up) < 0.15,
                         axang_quat(0.1 * jax.random.normal(k_q, (3,))), rand_quat(k_q))
        a0 = jax.random.uniform(k_a, (2,), minval=-1.0, maxval=1.0)   # joints as they land
        qpos = jnp.array(self.mj_model.qpos0).at[0:3].set(jnp.array([0.0, 0.0, 0.20]))
        qpos = qpos.at[3:7].set(quat).at[self.jq].set(a0 * Q_MAX)
        d = mjx.make_data(model).replace(qpos=qpos)
        d = mjx.forward(model, d)

        R = quat_to_mat(quat)
        # Mahony (yaw-free) initialised from the true attitude
        ahrs = mat_to_quat(R)
        v0, _, _ = self._imu_site_vel(d)
        up = R.T @ jnp.array([0.0, 0.0, G])
        push_at = jnp.where(self.push & (jax.random.uniform(k_push) < 0.6),
                            jax.random.randint(k_pt, (), 2 * CONTROL_HZ, 5 * CONTROL_HZ), -1)
        kw = jax.random.split(k_pw, 4)
        ang = jax.random.uniform(kw[0], minval=0, maxval=2 * jnp.pi)
        F = jax.random.uniform(kw[1], minval=0.3, maxval=1.2)
        wrench = jnp.concatenate([jnp.array([F * jnp.cos(ang), F * jnp.sin(ang),
                                             jax.random.uniform(kw[2], maxval=0.3)]),
                                  0.004 * jax.random.normal(kw[3], (3,))])
        push_len = jax.random.randint(kw[3], (), int(0.04 * PHYSICS_HZ), int(0.15 * PHYSICS_HZ))
        info = dict(
            rng=k_next, p=p, t=jnp.zeros((), jnp.int32),
            target=a0 * Q_MAX, buf=jnp.tile(a0 * Q_MAX, (MAX_LAT + 1, 1)),
            a_prev=jnp.zeros(2), a_prev2=jnp.zeros(2), ahrs=ahrs, v_prev=v0, acc_f=up, gyr_f=jnp.zeros(3),
            push_at=push_at, push_len=push_len, push_left=jnp.zeros((), jnp.int32), wrench=wrench,
        )
        return d, info

    def _obs(self, info):
        u = up_body(info["ahrs"])
        g = info["gyr_f"] * GYRO_OBS_SCALE
        return jnp.concatenate([u, g, info["a_prev"], info["a_prev2"]])

    def reset(self, rng):
        d, info = self._new_episode(rng)
        info["truncation"] = jnp.zeros(())
        info["success"] = jnp.zeros(())
        info["steps"] = jnp.zeros(())
        metrics = {"up": jnp.zeros(()), "arm_up": jnp.zeros(()), "success": jnp.zeros(()),
                   "nan_reset": jnp.zeros(())}
        return State(pipeline_state=d, obs=self._obs(info), reward=jnp.zeros(()),
                     done=jnp.zeros(()), metrics=metrics, info=info)

    def step(self, state, action):
        info = dict(state.info)
        p = info["p"]
        model = self._model(p)
        settling = info["t"] < self.settle_steps          # servos hold neutral, policy ignored
        a = jnp.where(settling, 0.0, jnp.clip(action, -1.0, 1.0))
        target = a * Q_MAX

        push_left = jnp.where(info["t"] == info["push_at"], info["push_len"], info["push_left"])
        rng, k_sub, k_reset = jax.random.split(info["rng"], 3)
        carry = (state.pipeline_state, info["buf"], info["ahrs"], info["v_prev"], info["acc_f"],
                 info["gyr_f"], push_left, info["wrench"], jnp.zeros(()))
        carry, _ = jax.lax.scan(lambda c, k: self._substep(c, k, model, p, target), carry,
                                jax.random.split(k_sub, SUBSTEPS))
        d, buf, ahrs, v_prev, acc_f, gyr_f, push_left, _, tau_sq = carry
        tau_sq = tau_sq / SUBSTEPS

        up = d.xmat[self.base_id][2, 2]
        arm_up = d.xmat[self.arm_id][2, 2]
        angvel = d.qvel[3:6]
        r_up = 0.5 * (up + 1.0)
        upright = r_up ** 4
        r_arm = upright * 0.5 * (arm_up + 1.0)
        da = a - info["a_prev"]
        # smoothness: the previous policy held upright with a +-0.1 period-2 dither; the
        # L1 term makes small dithers cost as much as they gain
        reward = (r_up + r_arm - 0.3 * jnp.sum(da ** 2) - 0.05 * jnp.sum(jnp.abs(da))
                  - 0.01 * tau_sq - 0.02 * upright * jnp.sum(angvel ** 2))
        success = ((up > 0.95) & (arm_up > 0.95)).astype(jnp.float32)

        info.update(rng=rng, buf=buf, ahrs=ahrs, v_prev=v_prev, acc_f=acc_f, gyr_f=gyr_f,
                    push_left=push_left, a_prev2=info["a_prev"], a_prev=a, target=target,
                    t=info["t"] + 1, success=success)
        obs = self._obs(info)

        # NaN guard + episode end -> start a new episode in place
        bad = jnp.isnan(d.qpos).any() | jnp.isnan(obs).any()
        trunc = (info["t"] >= self.max_steps) | bad
        new_d, new_info = self._new_episode(k_reset)
        sel = lambda x, y: jnp.where(trunc, x, y)
        d = jax.tree.map(sel, new_d, d)
        keep = {k: info[k] for k in new_info}
        merged = jax.tree.map(sel, new_info, keep)
        info.update(merged)
        # brax EpisodeWrapper adds 1 to info["steps"] and sets done/truncation when it
        # reaches episode_length; make that happen exactly when we reset in place.
        info["steps"] = (jnp.where(trunc, self.max_steps, info["t"]) - 1).astype(jnp.float32)
        obs = jnp.where(trunc, self._obs(info), obs)
        reward = jnp.where(bad, 0.0, reward)

        metrics = dict(state.metrics)          # keep keys added by wrappers (e.g. 'reward')
        metrics.update(up=jnp.where(bad, 0.0, up), arm_up=jnp.where(bad, 0.0, arm_up),
                       success=success, nan_reset=bad.astype(jnp.float32))
        return state.replace(pipeline_state=d, obs=obs, reward=reward,
                             done=jnp.zeros(()), metrics=metrics, info=info)
