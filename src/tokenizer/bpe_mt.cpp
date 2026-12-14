// CPU-mt tokenizer: privatized pair counts (one dense table per thread, no atomics), a parallel
// argmax and a parallel replace by ranges followed by a concatenation (a compaction).
#include <algorithm>

#include "tinyllm/threadpool.h"
#include "tokenizer/bpe_internal.h"

namespace tinyllm {

namespace {

// True when the left-to-right pass merges (a, b) starting at position i. For a != b every
// occurrence merges. For (a, a) only the even offsets of each run of a's merge.
bool startsMerge(const Tokens& s, size_t i, uint16_t a, uint16_t b) {
  if (i + 1 >= s.size() || s[i] != a || s[i + 1] != b) return false;
  if (a != b) return true;
  size_t runStart = i;
  while (runStart > 0 && s[runStart - 1] == a) --runStart;
  return (i - runStart) % 2 == 0;
}

// Each part replaces in its own range and writes to its own buffer; then the buffers are
// concatenated in order. A part only needs to know whether its first token is the right half of a
// merge that started in the previous part; from there the sequential rule gives the same result.
Tokens applyMergeMt(const Tokens& s, uint16_t a, uint16_t b, uint16_t id, ThreadPool& pool,
                    std::vector<Tokens>& parts) {
  for (Tokens& part : parts) part.clear();
  pool.parallelFor(s.size(), [&](size_t begin, size_t end, int part) {
    Tokens& out = parts[part];
    size_t i = begin;
    if (begin > 0 && begin < end && startsMerge(s, begin - 1, a, b)) ++i;
    while (i < end) {
      if (i + 1 < s.size() && s[i] == a && s[i + 1] == b) {   // may read s[end]: the pair crossing the border
        out.push_back(id);
        i += 2;
      } else {
        out.push_back(s[i++]);
      }
    }
  });

  std::vector<size_t> offset(parts.size() + 1, 0);
  for (size_t p = 0; p < parts.size(); ++p) offset[p + 1] = offset[p] + parts[p].size();
  Tokens out(offset.back());
  pool.parallelFor(parts.size(), [&](size_t begin, size_t end, int) {
    for (size_t p = begin; p < end; ++p) std::copy(parts[p].begin(), parts[p].end(), out.begin() + offset[p]);
  });
  return out;
}

}  // namespace

std::vector<Merge> trainBpeMt(const std::string& text, int numMerges, int threads) {
  checkNumMerges(numMerges);
  ThreadPool pool(threads);
  const size_t bins = static_cast<size_t>(kMaxVocab) * kMaxVocab;
  std::vector<std::vector<uint32_t>> local(pool.size(), std::vector<uint32_t>(bins));
  std::vector<uint32_t> count(bins);
  std::vector<uint32_t> partBest(pool.size());
  std::vector<size_t> partKey(pool.size());
  std::vector<Tokens> parts(pool.size());
  Tokens seq = bytesOf(text);
  std::vector<Merge> merges;

  for (int r = 0; r < numMerges; ++r) {
    // 1. privatized histogram: the pair (i, i+1) belongs to the part that owns i
    pool.parallelFor(seq.size(), [&](size_t begin, size_t end, int part) {
      std::vector<uint32_t>& c = local[part];
      std::fill(c.begin(), c.end(), 0u);
      for (size_t i = begin; i < end && i + 1 < seq.size(); ++i) ++c[pairKey(seq[i], seq[i + 1])];
    });
    // 2. merge the private tables and find the best pair of each range of keys
    pool.parallelFor(bins, [&](size_t begin, size_t end, int part) {
      for (size_t key = begin; key < end; ++key) {
        uint32_t total = 0;
        for (const std::vector<uint32_t>& c : local) total += c[key];
        count[key] = total;
      }
      partBest[part] = bestPairIn(count, begin, end, partKey[part]);
    });
    // 3. the parts cover increasing keys, so the first part with the maximum has the smallest key
    int winner = 0;
    for (int p = 1; p < pool.size(); ++p) {
      if (partBest[p] > partBest[winner]) winner = p;
    }
    if (partBest[winner] == 0) break;
    const size_t key = partKey[winner];
    const Merge m{static_cast<uint16_t>(key / kMaxVocab), static_cast<uint16_t>(key % kMaxVocab)};
    merges.push_back(m);
    // 4. replace and compact
    seq = applyMergeMt(seq, m.a, m.b, static_cast<uint16_t>(256 + r), pool, parts);
  }
  return merges;
}

Tokens encodeMt(const std::string& text, const std::vector<Merge>& merges, int threads) {
  ThreadPool pool(threads);
  std::vector<Tokens> parts(pool.size());
  Tokens seq = bytesOf(text);
  for (size_t r = 0; r < merges.size(); ++r) {
    seq = applyMergeMt(seq, merges[r].a, merges[r].b, static_cast<uint16_t>(256 + r), pool, parts);
  }
  return seq;
}

}  // namespace tinyllm
