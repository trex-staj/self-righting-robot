"""Constants shared by the simulator, the exporter and (through the generated
header) the ESP32 firmware. Change them here, retrain, re-export."""
import math

CONTROL_HZ = 50              # policy rate (robot and sim)
PHYSICS_HZ = 500             # MuJoCo step, also the IMU/Mahony rate
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ

Q_MAX = math.radians(80.0)   # action +-1 -> servo target +-80 deg from neutral

MAHONY_KP = 2.0              # Mahony proportional gain (same in firmware)
MAHONY_KI = 0.0

GYRO_OBS_SCALE = 0.25        # rad/s -> obs units

OBS_DIM = 10                 # up_body(3) gyro(3) a_prev(2) a_prev2(2)
ACT_DIM = 2


class Mahony:
    """Plain Mahony AHRS (no magnetometer). Pure Python floats: fast for tiny
    vectors and line-for-line the same as firmware/src/mahony.h."""

    def __init__(self, kp=MAHONY_KP, ki=MAHONY_KI):
        self.kp, self.ki = kp, ki
        self.reset()

    def reset(self, ax=0.0, ay=0.0, az=1.0):
        # initialise from an accelerometer reading (roll/pitch only)
        n = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        ax, ay, az = ax / n, ay / n, az / n
        roll = math.atan2(ay, az)
        pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        self.q = [cr * cp, sr * cp, cr * sp, -sr * sp]
        self.ix = self.iy = self.iz = 0.0

    def update(self, gx, gy, gz, ax, ay, az, dt):
        q0, q1, q2, q3 = self.q
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if n > 1e-6:
            ax, ay, az = ax / n, ay / n, az / n
            vx = 2.0 * (q1 * q3 - q0 * q2)
            vy = 2.0 * (q0 * q1 + q2 * q3)
            vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
            ex = ay * vz - az * vy
            ey = az * vx - ax * vz
            ez = ax * vy - ay * vx
            if self.ki > 0.0:
                self.ix += self.ki * ex * dt
                self.iy += self.ki * ey * dt
                self.iz += self.ki * ez * dt
                gx += self.ix; gy += self.iy; gz += self.iz
            gx += self.kp * ex
            gy += self.kp * ey
            gz += self.kp * ez
        gx *= 0.5 * dt; gy *= 0.5 * dt; gz *= 0.5 * dt
        q0, q1, q2, q3 = (q0 - q1 * gx - q2 * gy - q3 * gz,
                          q1 + q0 * gx + q2 * gz - q3 * gy,
                          q2 + q0 * gy - q1 * gz + q3 * gx,
                          q3 + q0 * gz + q1 * gy - q2 * gx)
        n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        self.q = [q0 / n, q1 / n, q2 / n, q3 / n]

    def up_body(self):
        """World +Z expressed in the body frame (unit vector)."""
        q0, q1, q2, q3 = self.q
        return (2.0 * (q1 * q3 - q0 * q2),
                2.0 * (q0 * q1 + q2 * q3),
                q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3)
