#pragma once
// MLP policy inference (Brax PPO, NormalTanh head):
//   normalise -> tanh(PW0) -> tanh(PW1) -> PW2 -> tanh  (deterministic action)
//
// The ESP32-C3 has no FPU (a float version takes ~10 ms), so the matrix products run
// in fixed point: hidden activations Q12 (int16), normalised inputs Q9 (int16, +-64:
// gyro inputs reach ~+-15 standard deviations while falling), weights int16 with one
// scale per layer,
// int64 accumulators, tanh from a 513-entry table with linear interpolation.
// Error vs. the float policy is ~1e-3 (checked by test_host/).
// Call policy_init() once before policy_forward().
// Pure C++, no Arduino dependency (also compiled by test_host/).
#include <math.h>
#include <stdint.h>
#include "policy_weights.h"

#define Q 12                       // hidden activations: value * 4096
#define QIN 9                      // normalised inputs: value * 512, range +-64
#define TANH_RANGE 4               // table covers [-4, 4)
#define TANH_STEP_SHIFT 6          // 64 Q12-units per table step -> 512 steps

static int16_t qW0[POLICY_H1][POLICY_OBS_DIM], qW1[POLICY_H2][POLICY_H1], qW2[POLICY_ACT_DIM][POLICY_H2];
static float kW[3];                // acc -> real value: 1 / (weight scale * 4096)
static int16_t tanh_lut[(2 * TANH_RANGE << (Q - TANH_STEP_SHIFT)) + 1];

static float quantize(const float* w, int16_t* q, int n, int qx = Q) {
  float m = 1e-9f;
  for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(w[i]));
  float s = 16383.0f / m;
  for (int i = 0; i < n; i++) q[i] = (int16_t)lrintf(w[i] * s);
  return 1.0f / (s * (float)(1 << qx));
}

static inline void policy_init() {
  kW[0] = quantize(&PW0[0][0], &qW0[0][0], POLICY_H1 * POLICY_OBS_DIM, QIN);
  kW[1] = quantize(&PW1[0][0], &qW1[0][0], POLICY_H2 * POLICY_H1);
  kW[2] = quantize(&PW2[0][0], &qW2[0][0], POLICY_ACT_DIM * POLICY_H2);
  const int n = sizeof(tanh_lut) / sizeof(tanh_lut[0]);
  for (int i = 0; i < n; i++) {
    float x = -TANH_RANGE + i * (1.0f / (1 << (Q - TANH_STEP_SHIFT)));
    tanh_lut[i] = (int16_t)lrintf(tanhf(x) * (1 << Q));
  }
}

static inline int16_t tanh_q(float pre) {
  int32_t x = (int32_t)(pre * (1 << Q)) + (TANH_RANGE << Q);   // shift to [0, 8)
  if (x <= 0) return -(1 << Q);
  if (x >= (2 * TANH_RANGE << Q)) return (1 << Q);
  int32_t i = x >> TANH_STEP_SHIFT, f = x & ((1 << TANH_STEP_SHIFT) - 1);
  return (int16_t)(tanh_lut[i] + (((tanh_lut[i + 1] - tanh_lut[i]) * f) >> TANH_STEP_SHIFT));
}

template <int OUT, int IN>
static inline void dense_tanh(const int16_t (&w)[OUT][IN], const float* b, float k,
                              const int16_t* x, int16_t* y) {
  for (int j = 0; j < OUT; j++) {
    int64_t acc = 0;
    for (int i = 0; i < IN; i++) acc += (int32_t)w[j][i] * x[i];
    y[j] = tanh_q((float)acc * k + b[j]);
  }
}

static inline void policy_forward(const float obs[POLICY_OBS_DIM], float act[POLICY_ACT_DIM]) {
  int16_t x[POLICY_OBS_DIM], h1[POLICY_H1], h2[POLICY_H2];
  for (int i = 0; i < POLICY_OBS_DIM; i++) {
    float v = (obs[i] - OBS_MEAN[i]) * OBS_INV_STD[i];
    v = v > 63.9f ? 63.9f : (v < -63.9f ? -63.9f : v);         // Q9 int16 range
    x[i] = (int16_t)lrintf(v * (1 << QIN));
  }
  dense_tanh(qW0, PB0, kW[0], x, h1);
  dense_tanh(qW1, PB1, kW[1], h1, h2);
  for (int j = 0; j < POLICY_ACT_DIM; j++) {
    int64_t acc = 0;
    for (int i = 0; i < POLICY_H2; i++) acc += (int32_t)qW2[j][i] * h2[i];
    act[j] = tanhf((float)acc * kW[2] + PB2[j]);
  }
}
