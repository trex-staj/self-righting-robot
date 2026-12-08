// Self-righting robot -- ESP32-C3 SuperMini + MPU6050 + 2x SG90
// 500 Hz: IMU read + Mahony.  50 Hz: policy -> servo targets.
//
// Serial menu (115200), '?' prints it on the board:
//   r  start/stop: stand still, on a fall wait STILL_S lying still, then the policy rises
//                               n  stop + servos to neutral
//   o  servos off (no PWM)      c  re-calibrate gyro (keep still)
//   i  IMU telemetry on/off     t  policy telemetry on/off
//   h  raw MPU6050 data on/off (registers as read + the same in g / C / dps, sensor axes)
//   a/z  J1 +-10 deg (manual)   s/x  J2 +-10 deg (manual)
//   + / -  servo speed limit x1.25 / x0.8 (saved; slower = calmer rise)
//   L  level calibration, two steps: robot standing on a flat surface -> L,
//      turn it 180 deg about the vertical -> L. Removes the accelerometer's own
//      offset and the sensor's mounting tilt (saved in flash).   K  clear it
#include <Arduino.h>
#include <Preferences.h>
#include <Wire.h>

#include "config.h"
#include "mahony.h"
#include "mpu6050.h"
#include "policy.h"
#include "servo_ledc.h"

static MPU6050 imu;
static Mahony ahrs(MAHONY_KP, MAHONY_KI);
static ServoLedc servo[2];

static float gyro_bias[3] = {0, 0, 0};
static float acc_bias[3] = {0, 0, 0};          // body frame, m/s^2 (level calibration)
static float level_a[3];                        // first level-calibration reading
static bool level_half = false;
static Preferences prefs;
static float gyro_body[3] = {0, 0, 0}, acc_body[3] = {0, 0, 9.81f};
static float a_prev[2] = {0, 0}, a_prev2[2] = {0, 0};
static float manual_q[2] = {0, 0};
static bool running = false, servos_on = false, tel_imu = false, tel_pol = false, tel_raw = false;
static uint32_t imu_ticks = 0, imu_errors = 0, max_policy_us = 0;
enum Mode { M_STAND, M_FALL, M_RIGHT };
static Mode mode = M_STAND;
static const char *MODE_NAME[] = {"STAND", "FALL ", "RIGHT"};
static int still_steps = 0, upright_steps = 0;   // counted in control steps
static float servo_tgt[2] = {0, 0}, servo_cmd[2] = {0, 0};   // auto mode, rad
static float servo_vel[2] = {0, 0};                          // rad/s of servo_cmd
static int right_steps = 0;                                  // control steps since rising began
static float slew_deg_s = SERVO_SLEW_DEG_S;                  // '+'/'-' over serial, saved

static const uint32_t IMU_PERIOD_US = 1000000UL / IMU_HZ;
static const int TICKS_PER_CONTROL = IMU_HZ / CONTROL_HZ;

// ------------------------------------------------------------------ helpers
static void setJoint(int i, float q_rad) {
  if (!servos_on) return;
  float us = SERVO_CENTER_US[i] + SERVO_DIR[i] * q_rad * SERVO_US_PER_RAD[i];
  us = constrain(us, SERVO_MIN_US, SERVO_MAX_US);
  servo[i].writeUs(us);
}

static bool readImuBody() {
  float a[3], g[3];
  if (!imu.read(a, g)) { imu_errors++; return false; }
  for (int i = 0; i < 3; i++) {
    acc_body[i] = IMU_SIGN[i] * a[IMU_AXIS[i]] - acc_bias[i];
    gyro_body[i] = IMU_SIGN[i] * g[IMU_AXIS[i]] - gyro_bias[i];
  }
  return true;
}

// Gyro bias = mean over a 1 s window in which the robot is still. A window counts as
// still when every gyro axis has std < GYRO_STILL_STD and the accelerometer magnitude
// std < ACC_STILL_STD; moving windows are thrown away and measured again. Gives up after
// max_ms (0 = never; at boot we wait as long as it takes) and keeps the old bias.
static bool calibrateGyro(uint32_t max_ms) {
  Serial.println("gyro calibration: keep the robot still...");
  float old[3] = {gyro_bias[0], gyro_bias[1], gyro_bias[2]};
  for (int i = 0; i < 3; i++) gyro_bias[i] = 0;
  uint32_t t_start = millis(), t_note = t_start;
  while (true) {
    double s[3] = {0, 0, 0}, ss[3] = {0, 0, 0}, sa = 0, ssa = 0;
    int n = 0;
    for (int k = 0; k < GYRO_CAL_SAMPLES; k++) {
      if (readImuBody()) {
        for (int i = 0; i < 3; i++) { s[i] += gyro_body[i]; ss[i] += gyro_body[i] * gyro_body[i]; }
        float am = sqrtf(acc_body[0] * acc_body[0] + acc_body[1] * acc_body[1] + acc_body[2] * acc_body[2]);
        sa += am; ssa += am * am;
        n++;
      }
      delayMicroseconds(IMU_PERIOD_US);
    }
    bool still = n > GYRO_CAL_SAMPLES / 2;
    float worst = 0;
    if (still) {
      for (int i = 0; i < 3; i++) {
        float sd = sqrtf(fmaxf(0, ss[i] / n - (s[i] / n) * (s[i] / n)));
        worst = fmaxf(worst, sd);
      }
      float sda = sqrtf(fmaxf(0, ssa / n - (sa / n) * (sa / n)));
      still = worst < GYRO_STILL_STD && sda < ACC_STILL_STD;
      for (int i = 0; i < 3; i++)   // a steady slow turn is quiet too: a real bias is small
        if (fabsf(s[i] / n) > GYRO_MAX_BIAS) still = false;
    }
    if (still) {
      for (int i = 0; i < 3; i++) gyro_bias[i] = s[i] / n;
      readImuBody();
      ahrs.reset(acc_body[0], acc_body[1], acc_body[2]);
      Serial.printf("gyro bias [rad/s]: %.4f %.4f %.4f (noise %.4f)\n",
                    gyro_bias[0], gyro_bias[1], gyro_bias[2], worst);
      return true;
    }
    uint32_t now = millis();
    if (max_ms && now - t_start > max_ms) {
      for (int i = 0; i < 3; i++) gyro_bias[i] = old[i];
      Serial.println(n ? "gyro calibration FAILED: robot kept moving, old bias kept ('c' to retry)"
                       : "gyro calibration FAILED: IMU not responding ('c' to retry)");
      return false;
    }
    if (now - t_note > 2000) {
      t_note = now;
      Serial.printf("  not still yet (gyro noise %.3f rad/s), waiting...\n", n ? worst : -1.0f);
    }
  }
}

// average accelerometer over 1 s without the stored bias (robot must be still)
static void averageAcc(float out[3]) {
  double s[3] = {0, 0, 0};
  int n = 0;
  for (int k = 0; k < IMU_HZ && n < IMU_HZ; k++) {
    if (readImuBody()) { for (int i = 0; i < 3; i++) s[i] += acc_body[i] + acc_bias[i]; n++; }
    delayMicroseconds(IMU_PERIOD_US);
  }
  for (int i = 0; i < 3; i++) out[i] = n ? s[i] / n : 0;
}

static void levelStep() {
  float m[3];
  averageAcc(m);
  if (!level_half) {
    for (int i = 0; i < 3; i++) level_a[i] = m[i];
    level_half = true;
    Serial.printf("level 1/2: acc %.3f %.3f %.3f g. Turn the robot 180 deg about the vertical "
                  "(same spot), let go, press L again\n", m[0] / 9.81f, m[1] / 9.81f, m[2] / 9.81f);
    return;
  }
  level_half = false;
  // X/Y: (A+B)/2 = what turns with the robot (sensor offset + mounting tilt);
  // (A-B)/2 = the surface's own tilt, which is not ours to remove.
  // Z: standing, the vertical axis should read 1 g; the rest is the sensor's Z offset
  // (the v3 robot's MPU6050 reads 0.87 g up, -1.17 g upside down: -0.15 g).
  acc_bias[0] = 0.5f * (level_a[0] + m[0]);
  acc_bias[1] = 0.5f * (level_a[1] + m[1]);
  acc_bias[2] = 0.5f * (level_a[2] + m[2]) - 9.81f;
  prefs.putBytes("acc_bias", acc_bias, sizeof(acc_bias));
  Serial.printf("level 2/2: acc %.3f %.3f %.3f g -> bias %.3f %.3f %.3f g (saved), surface tilt %.3f %.3f g\n",
                m[0] / 9.81f, m[1] / 9.81f, m[2] / 9.81f, acc_bias[0] / 9.81f, acc_bias[1] / 9.81f,
                acc_bias[2] / 9.81f,
                0.5f * (level_a[0] - m[0]) / 9.81f, 0.5f * (level_a[1] - m[1]) / 9.81f);
  readImuBody();
  ahrs.reset(acc_body[0], acc_body[1], acc_body[2]);
}

static void goNeutral() {
  running = false;
  a_prev[0] = a_prev[1] = a_prev2[0] = a_prev2[1] = 0;
  manual_q[0] = manual_q[1] = 0;
  servo_tgt[0] = servo_tgt[1] = servo_cmd[0] = servo_cmd[1] = 0;
  servo_vel[0] = servo_vel[1] = 0;
  setJoint(0, 0);
  if (servos_on) delay(SERVO_STAGGER_MS);   // don't start both servos in the same instant
  setJoint(1, 0);
}

// auto mode: move each servo toward its target at most slew_deg_s, and change that speed
// at most SERVO_ACCEL_DEG_S2 (config.h): a move ramps up and slows down before the target
// instead of jumping to full speed, which cuts the servos' start-up current peak.
static void driveServos() {
  const float dt = 1.0f / CONTROL_HZ;
  const float vmax = slew_deg_s * PI / 180.0f;
  const float amax = SERVO_ACCEL_DEG_S2 * PI / 180.0f;
  for (int i = 0; i < 2; i++) {
    float e = servo_tgt[i] - servo_cmd[i];
    // fastest speed from which the command can still stop at the target
    float v_des = constrain(copysignf(sqrtf(2.0f * amax * fabsf(e)), e), -vmax, vmax);
    servo_vel[i] += constrain(v_des - servo_vel[i], -amax * dt, amax * dt);
    float step = servo_vel[i] * dt;
    if (fabsf(step) > fabsf(e)) step = e;   // never pass the target
    servo_cmd[i] += step;
    servo_vel[i] = step / dt;
    setJoint(i, servo_cmd[i]);
  }
}

// ------------------------------------------------------------------- policy
static void controlStep() {
  float up[3];
  ahrs.upBody(up);
  float obs[POLICY_OBS_DIM] = {
      up[0], up[1], up[2],
      gyro_body[0] * GYRO_OBS_SCALE, gyro_body[1] * GYRO_OBS_SCALE, gyro_body[2] * GYRO_OBS_SCALE,
      a_prev[0], a_prev[1], a_prev2[0], a_prev2[1]};

  if (running) {
    float gn = sqrtf(gyro_body[0] * gyro_body[0] + gyro_body[1] * gyro_body[1] +
                     gyro_body[2] * gyro_body[2]);
    still_steps = gn < STILL_GYRO ? still_steps + 1 : 0;
    upright_steps = up[2] > UPRIGHT_COS ? upright_steps + 1 : 0;
    Mode prev = mode;
    switch (mode) {
      case M_STAND:
        if (up[2] < FALL_COS) mode = M_FALL;
        break;
      case M_FALL:   // servos keep holding neutral; let it land and settle
        if (still_steps >= (int)(STILL_S * CONTROL_HZ))
          mode = up[2] > UPRIGHT_COS ? M_STAND : M_RIGHT;
        break;
      case M_RIGHT:
        if (upright_steps >= (int)(UPRIGHT_S * CONTROL_HZ)) mode = M_STAND;
        break;
    }
    if (mode != prev) {
      Serial.printf("mode %s -> %s\n", MODE_NAME[prev], MODE_NAME[mode]);
      a_prev[0] = a_prev[1] = a_prev2[0] = a_prev2[1] = 0;   // fresh history each rise
      right_steps = 0;
      if (mode != M_RIGHT) servo_tgt[0] = servo_tgt[1] = 0;   // back to neutral, slewed
    }
  }

  if (running && mode == M_RIGHT) {
    uint32_t t0 = micros();
    float act[POLICY_ACT_DIM];
    policy_forward(obs, act);
    uint32_t dt = micros() - t0;
    if (dt > max_policy_us) max_policy_us = dt;
    // The policy (run mjx_selfright) holds upright with a period-2 limit cycle on J1
    // (+0.07/-0.12 every other step, from its own action-history feedback). Averaging
    // the last two actions cancels a period-2 signal exactly, for ~10 ms of lag.
    // The observation keeps the raw actions, as in training.
    // fade to neutral as the base comes up (config.h FADE_LO / FADE_HI): one motion, ends straight
    float w = (up[2] - FADE_LO) / (FADE_HI - FADE_LO);
    w = w < 0 ? 0 : (w > 1 ? 1 : w);
    for (int i = 0; i < 2; i++) servo_tgt[i] = (1.0f - w) * 0.5f * (act[i] + a_prev[i]) * Q_MAX_RAD;
    if (right_steps == 0) servo_tgt[1] = servo_cmd[1];   // J2 starts one step (20 ms) after J1
    right_steps++;
    a_prev2[0] = a_prev[0]; a_prev2[1] = a_prev[1];
    a_prev[0] = act[0];     a_prev[1] = act[1];
  }
  if (running) driveServos();

  static int div = 0;
  if (++div >= CONTROL_HZ / 10) {   // 10 Hz telemetry
    div = 0;
    if (tel_imu)
      Serial.printf("acc %.2f %.2f %.2f | gyro %.2f %.2f %.2f | up %.2f %.2f %.2f | err %lu\n",
                    acc_body[0] / 9.81f, acc_body[1] / 9.81f, acc_body[2] / 9.81f,
                    gyro_body[0], gyro_body[1], gyro_body[2], up[0], up[1], up[2],
                    (unsigned long)imu_errors);
    if (tel_raw) {   // straight from the MPU6050: sensor axes, no axis mapping, no calibration
      const int16_t* r = imu.raw;
      Serial.printf("raw acc %6d %6d %6d | temp %6d | gyro %6d %6d %6d || "
                    "acc %.3f %.3f %.3f g | %.1f C | gyro %.2f %.2f %.2f dps\n",
                    r[0], r[1], r[2], r[3], r[4], r[5], r[6],
                    r[0] / MPU6050::ACC_LSB_PER_G, r[1] / MPU6050::ACC_LSB_PER_G,
                    r[2] / MPU6050::ACC_LSB_PER_G, r[3] / 340.0f + 36.53f,
                    r[4] / MPU6050::GYRO_LSB_PER_DPS, r[5] / MPU6050::GYRO_LSB_PER_DPS,
                    r[6] / MPU6050::GYRO_LSB_PER_DPS);
    }
    if (tel_pol)
      Serial.printf("%s up %.2f %.2f %.2f | act %.2f %.2f | inf %luus\n", running ? MODE_NAME[mode] : "---",
                    up[0], up[1], up[2], a_prev[0], a_prev[1], (unsigned long)max_policy_us);
  }
}

static void printHelp() {
  Serial.println(
      "\n--- self-righting robot: commands ---\n"
      "  ?      this help\n"
      "  r      stop / start the automatic mode (stand -> fall -> wait -> rise)\n"
      "  n      servos to neutral (stops the automatic mode)\n"
      "  o      servos off (no PWM)\n"
      "  a / z  J1 (lower servo) +10 / -10 deg\n"
      "  s / x  J2 (upper servo) +10 / -10 deg\n"
      "  + / -  servo speed limit x1.25 / x0.8 (saved)\n"
      "  c      gyro calibration (keep the robot still)\n"
      "  L      level calibration: robot upright on a flat surface -> L,\n"
      "         turn it 180 deg on the spot -> L again (saved)\n"
      "  K      clear the level calibration\n"
      "  i      IMU telemetry on/off (body frame, calibrated)\n"
      "  h      raw MPU6050 data on/off (registers as read, sensor axes)\n"
      "  t      policy telemetry on/off");
  Serial.printf("now: auto mode %s%s, servos %s, speed limit %.0f deg/s, CPU %lu MHz\n",
                running ? "ON, " : "OFF", running ? MODE_NAME[mode] : "",
                servos_on ? "on" : "off", slew_deg_s, (unsigned long)getCpuFrequencyMhz());
  Serial.printf("     level bias %.3f %.3f %.3f g, gyro bias %.4f %.4f %.4f rad/s, IMU errors %lu\n",
                acc_bias[0] / 9.81f, acc_bias[1] / 9.81f, acc_bias[2] / 9.81f,
                gyro_bias[0], gyro_bias[1], gyro_bias[2], (unsigned long)imu_errors);
  Serial.printf("     telemetry: i %s, h %s, t %s\n", tel_imu ? "on" : "off",
                tel_raw ? "on" : "off", tel_pol ? "on" : "off");
}

static void startRun() {
  servos_on = true; max_policy_us = 0;
  goNeutral(); running = true;          // goNeutral clears running and the history
  float up[3]; ahrs.upBody(up);
  mode = up[2] < FALL_COS ? M_FALL : M_STAND;
  still_steps = upright_steps = 0;
  Serial.printf("policy RUNNING (fall -> wait %.1f s -> rise), mode %s\n", STILL_S, MODE_NAME[mode]);
}

static void handleSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    const float step = 10.0f * PI / 180.0f;
    switch (c) {
      case 'r':
        if (running) { goNeutral(); Serial.println("policy STOPPED"); }
        else startRun();
        break;
      case 'n': servos_on = true; goNeutral(); Serial.println("neutral"); break;
      case 'o': running = false; servos_on = false; servo[0].off(); servo[1].off(); Serial.println("servos off"); break;
      case 'c': { bool was = running; running = false; calibrateGyro(10000); running = was; } break;
      case 'i': tel_imu = !tel_imu; break;
      case 't': tel_pol = !tel_pol; break;
      case 'h': tel_raw = !tel_raw; break;
      case '?': printHelp(); break;
      case 'L': { bool was = running; running = false; levelStep(); running = was; } break;
      case '+': case '-':
        slew_deg_s *= (c == '+') ? 1.25f : 0.8f;
        slew_deg_s = constrain(slew_deg_s, 30.0f, 800.0f);
        prefs.putFloat("slew", slew_deg_s);
        Serial.printf("servo speed limit %.0f deg/s (saved)\n", slew_deg_s);
        break;
      case 'K':
        for (int i = 0; i < 3; i++) acc_bias[i] = 0;
        level_half = false;
        prefs.remove("acc_bias");
        Serial.println("level calibration cleared");
        break;
      case 'a': case 'z': case 's': case 'x': {
        running = false; servos_on = true;
        int j = (c == 'a' || c == 'z') ? 0 : 1;
        manual_q[j] += (c == 'a' || c == 's') ? step : -step;
        manual_q[j] = constrain(manual_q[j], -Q_MAX_RAD, Q_MAX_RAD);
        setJoint(j, manual_q[j]);
        Serial.printf("J%d = %.0f deg\n", j + 1, manual_q[j] * 180.0f / PI);
      } break;
      default: break;
    }
  }
}

// -------------------------------------------------------------------- main
void setup() {
  setCpuFrequencyMhz(CPU_MHZ);   // power saving, see config.h
  Serial.begin(115200);
  delay(1500);
  Serial.printf("\nself-righting robot (CPU %lu MHz)\n", (unsigned long)getCpuFrequencyMhz());
  prefs.begin("selfright", false);
  if (prefs.getBytes("acc_bias", acc_bias, sizeof(acc_bias)) == sizeof(acc_bias))
    Serial.printf("level calibration loaded: bias %.3f %.3f %.3f g\n", acc_bias[0] / 9.81f,
                  acc_bias[1] / 9.81f, acc_bias[2] / 9.81f);
  else
    Serial.println("no level calibration yet (stand the robot on a flat surface: L, turn 180 deg, L)");
  slew_deg_s = prefs.getFloat("slew", SERVO_SLEW_DEG_S);
  Serial.printf("servo speed limit %.0f deg/s ('+' / '-' to change)\n", slew_deg_s);

  servo[0].begin(PIN_SERVO1, LEDC_CHANNEL_0);
  servo[1].begin(PIN_SERVO2, LEDC_CHANNEL_1);
  // Servos stay unpowered (no PWM) until the gyro is calibrated; startRun() at the
  // end of setup() then switches them on.
  servos_on = false;
  servo[0].off(); servo[1].off();

  policy_init();
  {  // policy speed check (the C3 has no FPU; one call must fit well inside 20 ms)
    float o[POLICY_OBS_DIM] = {0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, a[POLICY_ACT_DIM];
    uint32_t t0 = micros();
    for (int i = 0; i < 20; i++) policy_forward(o, a);
    Serial.printf("policy inference: %lu us/call, upright action %.3f %.3f\n",
                  (unsigned long)((micros() - t0) / 20), a[0], a[1]);
  }

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  while (!imu.begin()) {
    Serial.printf("MPU6050 not found (WHO_AM_I 0x%02X). Check wiring: SDA=GPIO%d SCL=GPIO%d VCC=3V3 GND\n",
                  imu.who, PIN_SDA, PIN_SCL);
    delay(1000);
  }
  Serial.printf("MPU6050 ok (WHO_AM_I 0x%02X)\n", imu.who);
  calibrateGyro(0);       // boot: wait until the robot is put down and still
  // Auto-start (runs on battery with no computer attached): stand / fall / rise.
  // Over serial: 'r' stops and restarts it, 'o' switches the servos off.
  startRun();
  Serial.println("ready. '?' = help");
}

void loop() {
  static uint32_t next = micros();
  handleSerial();
  if ((int32_t)(micros() - next) < 0) return;
  next += IMU_PERIOD_US;
  if ((int32_t)(micros() - next) > (int32_t)(5 * IMU_PERIOD_US)) next = micros();  // overrun: resync

  static uint32_t last_imu = micros();
  uint32_t now = micros();
  float dt = (now - last_imu) * 1e-6f;          // measured, not assumed
  last_imu = now;
  if (dt > 0.02f) dt = 0.02f;
  if (readImuBody())
    ahrs.update(gyro_body[0], gyro_body[1], gyro_body[2],
                acc_body[0], acc_body[1], acc_body[2], dt);
  if (++imu_ticks % TICKS_PER_CONTROL == 0) controlStep();
}
