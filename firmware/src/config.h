#pragma once
// ---------------------------------------------------------------------------
//  Hardware configuration. Calibrate with the serial menu (see README.md).
// ---------------------------------------------------------------------------

// Pins (ESP32-C3 SuperMini). Avoid GPIO2/8/9 (strapping, LED, BOOT button).
#define PIN_SDA     6
#define PIN_SCL     7
// Swapped 2026-12-03: on the robot the lower servo's signal wire is on GPIO4 and the
// upper one's on GPIO3 (found by moving each joint and tilting the robot with the IMU on)
#define PIN_SERVO1  4   // J1 (lower servo): rotates link1 about base +X
#define PIN_SERVO2  3   // J2 (upper servo): rotates the arm about link1 +Y

// SG90 calibration: pulse (us) at the joint's zero position (CAD pose:
// link1 vertical, arm pointing straight up), us per radian, and direction.
//   joint angle q (rad, sim convention)  ->  us = CENTER + DIR * q * US_PER_RAD
// Sim convention (StackForce SelfRising 90S parts, see README):
//   base +X points away from the lower servo's horn, +Y away from the upper servo's horn.
//   J1 positive = right-hand rotation about +X (top of the links moves towards -Y),
//   J2 positive = arm tip moves towards +X.
static const float SERVO_CENTER_US[2]  = {1500.0f, 1500.0f};
static const float SERVO_US_PER_RAD[2] = {636.6f, 636.6f};   // ~1000 us per 90 deg
static const int   SERVO_DIR[2]        = {-1, -1};   // checked against the IMU 2026-12-03 (tilt test)
static const float SERVO_MIN_US = 500.0f, SERVO_MAX_US = 2500.0f;

// MPU6050 -> robot body frame (X/Y as above, Z up out of the base).
// body[i] = IMU_SIGN[i] * raw[IMU_AXIS[i]]. Check with the 'i' command:
//   lying flat         -> az ~ +1 g
//   +X end tilted down -> ax ~ -1 g
//   +Y side down       -> ay ~ -1 g
//   turn CCW seen from above -> gz > 0
// Measured 2026-12-03 on the v3 robot (new MPU6050, WHO_AM_I 0x68, flat on the tray
// floor, turned -90 deg about Z): body X = -raw Y, body Y = +raw X, body Z = +raw Z
static const int IMU_AXIS[3] = {1, 0, 2};
static const int IMU_SIGN[3] = {-1, +1, +1};

// Fall -> wait -> rise ('r' turns this on). Standing: servos hold neutral, no policy.
// Tilt past FALL_COS -> falling (servos still hold). Still for STILL_S -> righting (policy).
// Upright (up_z > UPRIGHT_COS) for UPRIGHT_S -> standing again.
static const float FALL_COS    = 0.707f;  // 45 deg
static const float UPRIGHT_COS = 0.95f;   // 18 deg
static const float STILL_GYRO  = 0.3f;    // rad/s, |gyro| below this counts as still
static const float STILL_S     = 0.5f;    // wait this long lying still before rising
static const float UPRIGHT_S   = 1.0f;
// Rising ends straight in one motion: the policy holds upright with the joints ~6 / -10 deg
// off neutral, and going back to neutral afterwards looked like a second move. While the
// base comes up (up_z from FADE_LO to FADE_HI) the servo targets fade from the policy's
// to neutral. If the robot tips back, up_z drops and the policy gets control back.
// In sim (v4_simultaneous) every side ends fully straight in 0.86-0.92 s, also with weak servos.
static const float FADE_LO     = 0.60f;   // 53 deg: policy only below this
static const float FADE_HI     = 0.95f;   // 18 deg: neutral only above this

// Power: the boost converter (MT3608) cannot supply both servos' start-up current, so
//  * the two servos never start a move in the same instant (STAGGER),
//  * servo targets move at most SERVO_SLEW_DEG_S. Slower also makes a calmer, show-friendly
//    rise: in sim the v3_mg90s policy still stands up from every side at 60 deg/s
//    (1.2-1.5 s) and fails at 40; 80 leaves a margin. Tune live with '+' / '-' (saved),
//  * servo speed changes at most SERVO_ACCEL_DEG_S2: moves ramp up instead of starting at
//    full speed. In sim (v4_simultaneous, 129 g robot, 30 starts) this cuts the peak servo
//    torque (~current) by ~27% (1.64 -> 1.19 of one stalled servo) and keeps 30/30 rises,
//    median 1.02 -> 1.13 s (at 80 deg/s); below 400 deg/s^2 rises start to fail,
//  * the CPU runs at 80 MHz instead of 160 (policy inference ~2 ms of the 20 ms step).
static const int   SERVO_STAGGER_MS   = 25;      // neutral moves: second servo this much later
static const float SERVO_SLEW_DEG_S   = 80.0f;   // default; '+'/'-' change it, kept in flash
static const float SERVO_ACCEL_DEG_S2 = 600.0f;
#define CPU_MHZ 80

#define GYRO_CAL_SAMPLES 500      // one 1 s calibration window at 500 Hz
static const float GYRO_STILL_STD = 0.02f;  // rad/s; sensor noise ~0.005, a hand ~0.05+
static const float ACC_STILL_STD  = 0.2f;   // m/s^2 (~0.02 g)
static const float GYRO_MAX_BIAS  = 0.3f;   // rad/s; this clone reads ~0.1 at rest

