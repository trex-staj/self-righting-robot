"""Gymnasium environment: 2-servo self-righting robot.

Observation (10):  up_body(3) from Mahony(IMU)   – same filter as firmware
                   gyro(3) * GYRO_OBS_SCALE
                   a_{t-1}(2), a_{t-2}(2)         – SG90 has no position feedback
Action (2):        servo targets in [-1, 1] -> +-Q_MAX rad
Goal:              base flat on the floor, arm pointing straight up.
"""
import math
import os

import gymnasium as gym
import mujoco
import numpy as np

from common import (ACT_DIM, CONTROL_HZ, GYRO_OBS_SCALE, OBS_DIM, PHYSICS_HZ,
                    Q_MAX, SUBSTEPS, Mahony)

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot.xml")
DT = 1.0 / PHYSICS_HZ
DLPF_ALPHA = DT / (DT + 1.0 / (2 * math.pi * 44.0))   # MPU6050 DLPF 44 Hz


def _rand_quat(rng):
    u1, u2, u3 = rng.random(3)
    return np.array([math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
                     math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
                     math.sqrt(u1) * math.sin(2 * math.pi * u3),
                     math.sqrt(u1) * math.cos(2 * math.pi * u3)])


class SelfRightEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(self, episode_s=8.0, randomize=True, push=True, render_mode=None):
        self.model = mujoco.MjModel.from_xml_path(XML)
        self.data = mujoco.MjData(self.model)
        self.randomize, self.push = randomize, push
        self.max_steps = int(episode_s * CONTROL_HZ)
        self.render_mode = render_mode
        self._renderer = None

        m = self.model
        self.base_id = m.body("base").id
        self.arm_id = m.body("arm").id
        self.j_qadr = [m.joint("j1").qposadr[0], m.joint("j2").qposadr[0]]
        self.j_dadr = [m.joint("j1").dofadr[0], m.joint("j2").dofadr[0]]
        self.gyro_adr = m.sensor("gyro").adr[0]
        self.acc_adr = m.sensor("acc").adr[0]

        # nominal values to randomise around
        self.nom_mass = m.body_mass.copy()
        self.nom_fric = m.geom_friction.copy()
        self.nom_damp = m.dof_damping.copy()
        self.nom_floss = m.dof_frictionloss.copy()

        hi = np.full(OBS_DIM, np.inf, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-hi, hi, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), dtype=np.float32)
        self.ahrs = Mahony()

    # ------------------------------------------------------------------ setup
    def _sample_params(self):
        r, m = self.np_random, self.model
        R = self.randomize
        u = (lambda lo, hi, nom: r.uniform(lo, hi)) if R else (lambda lo, hi, nom: nom)
        m.body_mass[:] = self.nom_mass * (r.uniform(0.85, 1.15, m.nbody) if R else 1.0)
        fr = u(0.4, 1.2, 0.8)
        m.geom_friction[:, 0] = fr
        m.dof_damping[:] = self.nom_damp * u(0.5, 2.0, 1.0)
        m.dof_frictionloss[:] = self.nom_floss * u(0.5, 2.0, 1.0)
        # SG90 servo model, independent per servo
        self.tau_max = np.array([u(0.08, 0.20, 0.14) for _ in range(2)])
        self.w_max = np.array([u(6.0, 11.0, 9.0) for _ in range(2)])
        self.kp = np.array([u(1.5, 5.0, 3.0) for _ in range(2)])
        self.kd = np.array([u(0.002, 0.01, 0.005) for _ in range(2)])
        self.deadband = np.array([u(0.0, 0.03, 0.015) for _ in range(2)])
        self.q_offset = np.array([u(-0.05, 0.05, 0.0) for _ in range(2)])  # horn misalignment
        self.latency = int(u(0, 12, 5))          # substeps (0..24 ms)
        # IMU
        self.gyro_noise = u(0.01, 0.06, 0.03)
        self.gyro_bias = r.uniform(-0.03, 0.03, 3) if R else np.zeros(3)
        self.acc_noise = u(0.05, 0.4, 0.2)
        tilt = r.normal(0, math.radians(2.0), 3) if R else np.zeros(3)
        c = np.zeros(9); mujoco.mju_quat2Mat(c, self._axang_quat(tilt)); self.imu_rot = c.reshape(3, 3)
        self.obs_delay = int(u(0, 1.999, 0))       # extra control-step delay of obs

    @staticmethod
    def _axang_quat(v):
        a = np.linalg.norm(v)
        if a < 1e-9:
            return np.array([1.0, 0, 0, 0])
        ax = v / a
        return np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * ax])

    # ------------------------------------------------------------- simulation
    def _servo_torque(self, target):
        d = self.data
        tau = np.zeros(2)
        for i in range(2):
            q = d.qpos[self.j_qadr[i]]
            qd = d.qvel[self.j_dadr[i]]
            err = target[i] + self.q_offset[i] - q
            if abs(err) < self.deadband[i]:
                err = 0.0
            t = self.kp[i] * err - self.kd[i] * qd
            # linear torque-speed curve: less torque available when already moving that way
            if t * qd > 0:
                avail = self.tau_max[i] * max(0.0, 1.0 - abs(qd) / self.w_max[i])
            else:
                avail = self.tau_max[i]
            tau[i] = min(max(t, -avail), avail)
        return tau

    def _imu_read(self):
        d = self.data
        g = self.imu_rot @ d.sensordata[self.gyro_adr:self.gyro_adr + 3]
        a = self.imu_rot @ d.sensordata[self.acc_adr:self.acc_adr + 3]
        r = self.np_random
        g = g + self.gyro_bias + r.normal(0, self.gyro_noise, 3)
        a = a + r.normal(0, self.acc_noise, 3)
        return g, a

    def _physics_step(self):
        d = self.data
        self.cmd_queue.append(self.target.copy())
        tgt = self.cmd_queue.pop(0)
        d.ctrl[:] = self._servo_torque(tgt)
        if self.push_left > 0:
            d.xfrc_applied[self.base_id, :] = self.push_wrench
            self.push_left -= 1
        else:
            d.xfrc_applied[self.base_id, :] = 0.0
        mujoco.mj_step(self.model, self.data)
        g, a = self._imu_read()
        self.gyr_f += DLPF_ALPHA * (g - self.gyr_f)      # MPU6050 DLPF 44 Hz
        self.acc_f += DLPF_ALPHA * (a - self.acc_f)
        g, a = self.gyr_f, self.acc_f
        self.ahrs.update(g[0], g[1], g[2], a[0], a[1], a[2], DT)
        self.last_gyro = g

    def _raw_obs(self):
        up = self.ahrs.up_body()
        g = self.last_gyro * GYRO_OBS_SCALE
        return np.array([up[0], up[1], up[2], g[0], g[1], g[2],
                         self.a_prev[0], self.a_prev[1], self.a_prev2[0], self.a_prev2[1]],
                        dtype=np.float32)

    def _obs(self):
        self.obs_hist.append(self._raw_obs())
        self.obs_hist = self.obs_hist[-3:]
        o = self.obs_hist[-1 - min(self.obs_delay, len(self.obs_hist) - 1)].copy()
        # action history is known exactly on the robot, never delayed
        o[6:8], o[8:10] = self.a_prev, self.a_prev2
        return o

    # --------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r, m, d = self.np_random, self.model, self.data
        self._sample_params()
        mujoco.mj_resetData(m, d)

        # random start: 15% upright, rest arbitrary orientation, dropped from 20 cm (robot is 18 cm tall)
        if r.random() < 0.15:
            quat = self._axang_quat(r.normal(0, 0.1, 3))
        else:
            quat = _rand_quat(r)
        d.qpos[0:3] = [0, 0, 0.20]
        d.qpos[3:7] = quat
        a0 = r.uniform(-1, 1, 2)
        for i in range(2):
            d.qpos[self.j_qadr[i]] = a0[i] * Q_MAX
        mujoco.mj_forward(m, d)

        self.target = a0 * Q_MAX
        self.cmd_queue = [self.target.copy() for _ in range(self.latency)]
        self.a_prev = a0.astype(np.float32)
        self.a_prev2 = a0.astype(np.float32)
        self.push_left, self.push_wrench = 0, np.zeros(6)
        self.last_gyro = np.zeros(3)
        self.obs_hist = []

        # settle for 0.6 s holding the random pose; IMU filter runs (as on boot)
        g, a = self._imu_read()
        self.ahrs.reset(a[0], a[1], a[2])
        self.gyr_f, self.acc_f = np.zeros(3), a.copy()
        for _ in range(int(0.6 * PHYSICS_HZ)):
            self._physics_step()

        self.t = 0
        self.push_at = r.integers(int(2.0 * CONTROL_HZ), int(5.0 * CONTROL_HZ)) \
            if (self.push and r.random() < 0.6) else -1
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.target = a.astype(np.float64) * Q_MAX

        if self.t == self.push_at:   # "knock it over by hand"
            r = self.np_random
            ang = r.uniform(0, 2 * math.pi)
            F = r.uniform(0.3, 1.2)
            self.push_wrench = np.array([F * math.cos(ang), F * math.sin(ang), r.uniform(0, 0.3),
                                         *r.normal(0, 0.004, 3)])
            self.push_left = int(r.uniform(0.04, 0.15) * PHYSICS_HZ)

        tau_sq = 0.0
        for _ in range(SUBSTEPS):
            self._physics_step()
            tau_sq += float(np.sum((self.data.ctrl / self.tau_max) ** 2))
        tau_sq /= SUBSTEPS

        d = self.data
        up = d.xmat[self.base_id][8]             # base z-axis . world z
        arm_up = d.xmat[self.arm_id][8]          # arm z-axis . world z
        angvel = d.qvel[3:6]
        r_up = 0.5 * (up + 1.0)
        upright = r_up ** 4
        r_arm = upright * 0.5 * (arm_up + 1.0)
        reward = (1.0 * r_up + 1.0 * r_arm
                  - 0.05 * float(np.sum((a - self.a_prev) ** 2))
                  - 0.01 * tau_sq
                  - 0.02 * upright * float(np.sum(angvel ** 2)))

        self.a_prev2, self.a_prev = self.a_prev, a
        self.t += 1
        trunc = self.t >= self.max_steps
        info = {"up": up, "arm_up": arm_up,
                "success": bool(up > 0.95 and arm_up > 0.95)}
        return self._obs(), float(reward), False, trunc, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.distance, self._cam.elevation, self._cam.azimuth = 0.42, -18, 135
        self._cam.lookat[:] = self.data.xpos[self.base_id] + [0, 0, 0.06]
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()
