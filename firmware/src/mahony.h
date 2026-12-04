#pragma once
// Mahony AHRS -- line-for-line the same as sim/common.py:Mahony.
#include <math.h>

struct Mahony {
  float kp, ki;
  float q0 = 1, q1 = 0, q2 = 0, q3 = 0;
  float ix = 0, iy = 0, iz = 0;

  Mahony(float kp_, float ki_) : kp(kp_), ki(ki_) {}

  void reset(float ax, float ay, float az) {
    float n = sqrtf(ax * ax + ay * ay + az * az);
    if (n < 1e-6f) { ax = 0; ay = 0; az = 1; n = 1; }
    ax /= n; ay /= n; az /= n;
    float roll = atan2f(ay, az);
    float pitch = atan2f(-ax, sqrtf(ay * ay + az * az));
    float cr = cosf(roll / 2), sr = sinf(roll / 2);
    float cp = cosf(pitch / 2), sp = sinf(pitch / 2);
    q0 = cr * cp; q1 = sr * cp; q2 = cr * sp; q3 = -sr * sp;
    ix = iy = iz = 0;
  }

  void update(float gx, float gy, float gz, float ax, float ay, float az, float dt) {
    float n = sqrtf(ax * ax + ay * ay + az * az);
    if (n > 1e-6f) {
      ax /= n; ay /= n; az /= n;
      float vx = 2.0f * (q1 * q3 - q0 * q2);
      float vy = 2.0f * (q0 * q1 + q2 * q3);
      float vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
      float ex = ay * vz - az * vy;
      float ey = az * vx - ax * vz;
      float ez = ax * vy - ay * vx;
      if (ki > 0.0f) {
        ix += ki * ex * dt; iy += ki * ey * dt; iz += ki * ez * dt;
        gx += ix; gy += iy; gz += iz;
      }
      gx += kp * ex; gy += kp * ey; gz += kp * ez;
    }
    gx *= 0.5f * dt; gy *= 0.5f * dt; gz *= 0.5f * dt;
    float a0 = q0 - q1 * gx - q2 * gy - q3 * gz;
    float a1 = q1 + q0 * gx + q2 * gz - q3 * gy;
    float a2 = q2 + q0 * gy - q1 * gz + q3 * gx;
    float a3 = q3 + q0 * gz + q1 * gy - q2 * gx;
    n = sqrtf(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
    q0 = a0 / n; q1 = a1 / n; q2 = a2 / n; q3 = a3 / n;
  }

  // world +Z expressed in the body frame
  void upBody(float up[3]) const {
    up[0] = 2.0f * (q1 * q3 - q0 * q2);
    up[1] = 2.0f * (q0 * q1 + q2 * q3);
    up[2] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
  }
};
