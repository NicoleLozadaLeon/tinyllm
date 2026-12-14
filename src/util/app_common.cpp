#include "tinyllm/app_common.h"

#include <random>
#include <stdexcept>
#include <thread>

namespace tinyllm {

Weights weightsFromArgs(const Args& args) {
  if (!args.has("weights")) throw std::invalid_argument("--weights PATH is required");
  Weights w = loadWeights(args.get("weights", ""));
  if (args.has("window")) w.cfg.window = args.getInt("window", 0);   // same weights, banded attention
  return w;
}

SamplingParams samplingFromArgs(const Args& args) {
  SamplingParams p;
  p.greedy = !(args.has("temperature") || args.has("top-k") || args.has("top-p"));
  p.temperature = static_cast<float>(args.getDouble("temperature", 1.0));
  p.topK = args.getInt("top-k", 0);
  p.topP = static_cast<float>(args.getDouble("top-p", 1.0));
  return p;
}

int threadsFromArgs(const Args& args) {
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  return args.getInt("threads", hw > 0 ? hw : 2);
}

std::vector<int> randomTokens(int n, int vocab, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> id(0, vocab - 1);
  std::vector<int> tokens(n);
  for (int& t : tokens) t = id(rng);
  return tokens;
}

std::string configLabel(const Config& c) {
  return "d" + std::to_string(c.dModel) + " L" + std::to_string(c.nLayers) + " H" + std::to_string(c.nHeads) +
         " ctx" + std::to_string(c.context) + " w" + std::to_string(c.window);
}

}  // namespace tinyllm
