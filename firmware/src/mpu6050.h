#pragma once
// Minimal MPU6050 driver: 500 Hz, DLPF 44 Hz, +-4 g, +-1000 dps.
#include <Arduino.h>
#include <Wire.h>

class MPU6050 {
 public:
  static constexpr uint8_t ADDR = 0x68;
  static constexpr float ACC_LSB_PER_G = 8192.0f;      // +-4 g
  static constexpr float GYRO_LSB_PER_DPS = 32.8f;     // +-1000 dps
  static constexpr float G = 9.80665f;

  uint8_t who = 0;
  // last raw read, registers 0x3B..0x48 as sent by the sensor (sensor axes, no scaling):
  // acc X, Y, Z, temperature, gyro X, Y, Z
  int16_t raw[7] = {0, 0, 0, 0, 0, 0, 0};

  bool begin() {
    who = read8(0x75);
    write8(0x6B, 0x80); delay(100);   // reset
    write8(0x6B, 0x01);               // wake, PLL on X gyro
    delay(10);
    write8(0x1A, 0x03);               // DLPF 44 Hz -> internal 1 kHz
    write8(0x19, 0x01);               // sample rate 1k/(1+1) = 500 Hz
    write8(0x1B, 0x10);               // gyro +-1000 dps
    write8(0x1C, 0x08);               // accel +-4 g
    return who == 0x68 || who == 0x70 || who == 0x72 || who == 0x98;  // clones differ
  }

  // acc in m/s^2, gyro in rad/s, raw sensor axes
  bool read(float acc[3], float gyro[3]) {
    Wire.beginTransmission(ADDR);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom((int)ADDR, 14) != 14) return false;
    int16_t* v = raw;
    for (int i = 0; i < 7; i++) v[i] = (int16_t)((Wire.read() << 8) | Wire.read());
    for (int i = 0; i < 3; i++) {
      acc[i] = v[i] / ACC_LSB_PER_G * G;
      gyro[i] = v[4 + i] / GYRO_LSB_PER_DPS * (PI / 180.0f);
    }
    return true;
  }

 private:
  void write8(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(ADDR); Wire.write(reg); Wire.write(val); Wire.endTransmission();
  }
  uint8_t read8(uint8_t reg) {
    Wire.beginTransmission(ADDR); Wire.write(reg); Wire.endTransmission(false);
    Wire.requestFrom((int)ADDR, 1);
    return Wire.available() ? Wire.read() : 0;
  }
};
