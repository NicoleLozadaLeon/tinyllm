#pragma once
// Pieces shared by the CPU-seq and CPU-mt tokenizers.
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tinyllm/tokenizer.h"

namespace tinyllm {

inline size_t pairKey(uint16_t a, uint16_t b) {
  return static_cast<size_t>(a) * kMaxVocab + b;
}

inline void checkNumMerges(int numMerges) {
  if (numMerges < 0 || 256 + numMerges > kMaxVocab) {
    throw std::invalid_argument("numMerges must be in 0..768 (vocabulary of at most 1024)");
  }
}

// Scans keys [begin, end) in increasing order. Strict ">" keeps the smallest key on ties (D03).
// Returns the count of the best pair (0 when no pair occurs).
inline uint32_t bestPairIn(const std::vector<uint32_t>& count, size_t begin, size_t end, size_t& bestKey) {
  uint32_t bestCount = 0;
  for (size_t key = begin; key < end; ++key) {
    if (count[key] > bestCount) {
      bestCount = count[key];
      bestKey = key;
    }
  }
  return bestCount;
}

}  // namespace tinyllm
