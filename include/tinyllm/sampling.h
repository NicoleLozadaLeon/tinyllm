#pragma once
// Sampling of one token from one row of logits. The random number u in [0, 1) comes from the
// caller (one std::mt19937 per request, decision D12), so CPU and GPU pick the same token for the
// same u (except on exact ties of probabilities).
//   order: temperature -> softmax -> sort (probability desc, id asc) -> top-k -> top-p -> pick
//   top-p keeps token i while the mass before it is < topP (same rule as bench_torch.py)
//   pick: the first kept token whose cumulative probability is > u * (kept mass)

namespace tinyllm {

struct SamplingParams {
  bool greedy = true;
  float temperature = 1.f;
  int topK = 0;      // 0 = off
  float topP = 1.f;  // 1 = off
};

int argmax(const float* x, int n);   // ties: the smallest id, like torch.argmax
int sampleToken(const float* logits, int vocab, const SamplingParams& p, float u);

}  // namespace tinyllm
