#pragma once
// Minimal test helpers: every CHECK prints PASS/FAIL; main returns failures() (0 = all passed).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace check {

inline int& failureCount() {
  static int count = 0;
  return count;
}

inline void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++failureCount();
}

inline int failures() {
  std::printf("\n%s: %d failure(s)\n", failureCount() == 0 ? "ALL PASSED" : "FAILED", failureCount());
  return failureCount() == 0 ? 0 : 1;
}

inline float maxAbsDiff(const float* a, const float* b, size_t n) {
  float m = 0.f;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

inline float maxAbs(const float* a, size_t n) {
  float m = 0.f;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i]));
  return m;
}

inline std::vector<float> randomVector(size_t n, unsigned seed, float scale = 1.f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = normal(rng);
  return v;
}

inline std::string fmt(const char* format, double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, format, value);
  return buffer;
}

}  // namespace check
