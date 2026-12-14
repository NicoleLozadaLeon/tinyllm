#pragma once
// Options that several apps share.
//   --weights PATH   weights.bin            --impl cpu-seq|cpu-mt|gpu-naive|gpu-opt
//   --threads N      CPU-mt threads          --window W   overrides the window of the header
//   --temperature T --top-k K --top-p P     sampling (greedy when none of the three is given)
#include <string>
#include <vector>

#include "tinyllm/engine.h"
#include "tinyllm/sampling.h"
#include "tinyllm/util.h"
#include "tinyllm/weights.h"

namespace tinyllm {

Weights weightsFromArgs(const Args& args);
SamplingParams samplingFromArgs(const Args& args);
int threadsFromArgs(const Args& args);   // --threads, default: every hardware thread
std::vector<int> randomTokens(int n, int vocab, unsigned seed);
std::string configLabel(const Config& c);   // "d256 L6 H4 ctx256 w0"

}  // namespace tinyllm
