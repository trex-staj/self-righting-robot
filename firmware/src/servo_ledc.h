#pragma once
// 50 Hz servo PWM on the ESP32-C3 LEDC peripheral (ESP-IDF API: works with
// Arduino-ESP32 core 2.x and 3.x alike).
#include <Arduino.h>
#include "driver/ledc.h"

static bool g_servo_timer_ok = false;

class ServoLedc {
 public:
  void begin(int pin, ledc_channel_t ch) {
    ch_ = ch;
    if (!g_servo_timer_ok) {
      ledc_timer_config_t t = {};
      t.speed_mode = LEDC_LOW_SPEED_MODE;
      t.duty_resolution = LEDC_TIMER_14_BIT;
      t.timer_num = LEDC_TIMER_0;
      t.freq_hz = 50;
      t.clk_cfg = LEDC_AUTO_CLK;
      ledc_timer_config(&t);
      g_servo_timer_ok = true;
    }
    ledc_channel_config_t c = {};
    c.gpio_num = pin;
    c.speed_mode = LEDC_LOW_SPEED_MODE;
    c.channel = ch;
    c.intr_type = LEDC_INTR_DISABLE;
    c.timer_sel = LEDC_TIMER_0;
    c.duty = 0;
    c.hpoint = 0;
    ledc_channel_config(&c);
  }

  void writeUs(float us) {
    uint32_t duty = (uint32_t)(us * 16384.0f / 20000.0f);
    ledc_set_duty(LEDC_LOW_SPEED_MODE, ch_, duty);
    ledc_update_duty(LEDC_LOW_SPEED_MODE, ch_);
  }

  void off() { writeUs(0); }

 private:
  ledc_channel_t ch_ = LEDC_CHANNEL_0;
};
