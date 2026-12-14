#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "tinyllm/sampling.h"

namespace tinyllm {

int argmax(const float* x, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i) {
    if (x[i] > x[best]) best = i;
  }
  return best;
}

int sampleToken(const float* logits, int vocab, const SamplingParams& p, float u) {
  if (p.greedy || p.temperature <= 0.f) return argmax(logits, vocab);

  const float maxLogit = logits[argmax(logits, vocab)];
  std::vector<float> prob(vocab);
  for (int i = 0; i < vocab; ++i) prob[i] = std::exp((logits[i] - maxLogit) / p.temperature);

  std::vector<int> order(vocab);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return prob[x] > prob[y]; });

  int kept = p.topK > 0 && p.topK < vocab ? p.topK : vocab;
  float keptMass = 0.f;
  for (int i = 0; i < kept; ++i) keptMass += prob[order[i]];

  if (p.topP < 1.f) {
    float before = 0.f;
    int n = 0;
    while (n < kept && before < p.topP * keptMass) before += prob[order[n++]];
    kept = std::max(n, 1);
    keptMass = 0.f;
    for (int i = 0; i < kept; ++i) keptMass += prob[order[i]];
  }

  const float target = u * keptMass;
  float cumulative = 0.f;
  for (int i = 0; i < kept; ++i) {
    cumulative += prob[order[i]];
    if (cumulative > target) return order[i];
  }
  return order[kept - 1];
}

}  // namespace tinyllm
