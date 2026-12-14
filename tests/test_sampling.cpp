// CPU sampler: greedy, top-k = 1, tiny top-p, and the frequencies of 100 000 draws.
#include <cmath>
#include <random>

#include "check.h"
#include "tinyllm/sampling.h"

using namespace tinyllm;

int main() {
  const std::vector<float> logits = {1.f, 3.f, 0.5f, 3.f, -2.f, 2.f, 0.f, 1.5f};
  const int vocab = static_cast<int>(logits.size());
  check::expect(argmax(logits.data(), vocab) == 1, "argmax picks the smallest id on ties");
  check::expect(sampleToken(logits.data(), vocab, SamplingParams{}, 0.7f) == 1, "greedy = argmax");

  bool topK1 = true, tinyTopP = true;
  for (float u : {0.f, 0.3f, 0.99f}) {
    topK1 = topK1 && sampleToken(logits.data(), vocab, {false, 1.f, 1, 1.f}, u) == 1;
    tinyTopP = tinyTopP && sampleToken(logits.data(), vocab, {false, 1.f, 0, 1e-6f}, u) == 1;
  }
  check::expect(topK1, "top-k = 1 gives the greedy token");
  check::expect(tinyTopP, "top-p close to 0 gives the greedy token");

  // frequencies of 100 000 draws against softmax(logits / T)
  const float T = 0.8f;
  std::vector<double> prob(vocab);
  double sum = 0;
  for (int i = 0; i < vocab; ++i) sum += prob[i] = std::exp(logits[i] / T);
  for (double& p : prob) p /= sum;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  std::vector<int> count(vocab, 0);
  const int draws = 100000;
  for (int i = 0; i < draws; ++i) ++count[sampleToken(logits.data(), vocab, {false, T, 0, 1.f}, uniform(rng))];
  double worst = 0;
  for (int i = 0; i < vocab; ++i) worst = std::max(worst, std::fabs(count[i] / double(draws) - prob[i]));
  check::expect(worst < 0.01, "100 000 draws match softmax(logits / T) within 1 %  (worst " + check::fmt("%.4f", worst) + ")");

  // top-p 0.9: only the tokens whose preceding mass is < 0.9 can appear
  std::vector<int> seen(vocab, 0);
  for (int i = 0; i < 20000; ++i) ++seen[sampleToken(logits.data(), vocab, {false, 1.f, 0, 0.9f}, uniform(rng))];
  check::expect(seen[4] == 0 && seen[6] == 0, "top-p 0.9 never samples the two least likely tokens");
  return check::failures();
}
