// Host test: the firmware's fixed-point MLP must reproduce the Python float policy
// (tolerance 5e-3 on actions in [-1, 1]).
//   g++ -O2 -I../src test_policy.cpp -o test_policy && ./test_policy
#include <cmath>
#include <cstdio>

#include "policy.h"
#include "policy_test_vectors.h"

int main() {
  policy_init();
  float worst = 0;
  for (int k = 0; k < N_TEST; k++) {
    float act[POLICY_ACT_DIM];
    policy_forward(TEST_OBS[k], act);
    for (int j = 0; j < POLICY_ACT_DIM; j++) worst = fmaxf(worst, fabsf(act[j] - TEST_ACT[k][j]));
  }
  printf("max |firmware - python| = %.2e  ->  %s\n", worst, worst < 5e-3f ? "PASS" : "FAIL");
  return worst < 5e-3f ? 0 : 1;
}
