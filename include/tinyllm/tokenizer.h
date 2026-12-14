#pragma once
// Byte-pair encoding on the bytes of the whole text (no pre-tokenization, decision D01).
// Merge r creates token 256 + r. Ties between pairs with the same count go to the smallest
// key a * kMaxVocab + b (D03), so CPU-seq, CPU-mt and GPU learn exactly the same merges.
#include <cstdint>
#include <string>
#include <vector>

namespace tinyllm {

constexpr int kMaxVocab = 1024;

struct Merge {
  uint16_t a, b;
};

using Tokens = std::vector<uint16_t>;

Tokens bytesOf(const std::string& text);
// One left-to-right pass: every non-overlapping (a, b) becomes id. In a run "aaa" of a pair (a, a)
// only positions 0-1 merge.
Tokens applyMerge(const Tokens& seq, uint16_t a, uint16_t b, uint16_t id);

std::vector<Merge> trainBpe(const std::string& text, int numMerges);                  // CPU-seq
std::vector<Merge> trainBpeMt(const std::string& text, int numMerges, int threads);   // CPU-mt
std::vector<Merge> trainBpeGpu(const std::string& text, int numMerges);               // GPU

Tokens encode(const std::string& text, const std::vector<Merge>& merges);
Tokens encodeMt(const std::string& text, const std::vector<Merge>& merges, int threads);
Tokens encodeGpu(const std::string& text, const std::vector<Merge>& merges);
std::string decode(const Tokens& ids, const std::vector<Merge>& merges);

std::vector<int> toInts(const Tokens& ids);
Tokens fromInts(const std::vector<int>& ids);

void saveMerges(const std::string& path, const std::vector<Merge>& merges);   // one "a b" per line
std::vector<Merge> loadMerges(const std::string& path);
std::string readFile(const std::string& path);
void writeTokens(const std::string& path, const uint16_t* ids, size_t count);   // little-endian uint16
Tokens readTokens(const std::string& path);

}  // namespace tinyllm
