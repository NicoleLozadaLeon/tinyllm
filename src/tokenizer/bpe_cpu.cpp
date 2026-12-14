#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "tokenizer/bpe_internal.h"

namespace tinyllm {

Tokens bytesOf(const std::string& text) {
  Tokens seq(text.size());
  for (size_t i = 0; i < text.size(); ++i) seq[i] = static_cast<unsigned char>(text[i]);
  return seq;
}

Tokens applyMerge(const Tokens& seq, uint16_t a, uint16_t b, uint16_t id) {
  Tokens out;
  out.reserve(seq.size());
  for (size_t i = 0; i < seq.size();) {
    if (i + 1 < seq.size() && seq[i] == a && seq[i + 1] == b) {
      out.push_back(id);
      i += 2;
    } else {
      out.push_back(seq[i++]);
    }
  }
  return out;
}

std::vector<Merge> trainBpe(const std::string& text, int numMerges) {
  checkNumMerges(numMerges);
  Tokens seq = bytesOf(text);
  std::vector<uint32_t> count(static_cast<size_t>(kMaxVocab) * kMaxVocab);
  std::vector<Merge> merges;
  for (int r = 0; r < numMerges; ++r) {
    std::fill(count.begin(), count.end(), 0u);
    for (size_t i = 0; i + 1 < seq.size(); ++i) ++count[pairKey(seq[i], seq[i + 1])];
    size_t key = 0;
    if (bestPairIn(count, 0, count.size(), key) == 0) break;   // nothing left to merge
    const Merge m{static_cast<uint16_t>(key / kMaxVocab), static_cast<uint16_t>(key % kMaxVocab)};
    merges.push_back(m);
    seq = applyMerge(seq, m.a, m.b, static_cast<uint16_t>(256 + r));
  }
  return merges;
}

Tokens encode(const std::string& text, const std::vector<Merge>& merges) {
  Tokens seq = bytesOf(text);
  for (size_t r = 0; r < merges.size(); ++r) {
    seq = applyMerge(seq, merges[r].a, merges[r].b, static_cast<uint16_t>(256 + r));
  }
  return seq;
}

std::string decode(const Tokens& ids, const std::vector<Merge>& merges) {
  std::vector<std::string> bytes(256 + merges.size());
  for (int c = 0; c < 256; ++c) bytes[c] = std::string(1, static_cast<char>(c));
  for (size_t r = 0; r < merges.size(); ++r) bytes[256 + r] = bytes[merges[r].a] + bytes[merges[r].b];
  std::string text;
  for (uint16_t id : ids) {
    if (id >= bytes.size()) throw std::out_of_range("token id " + std::to_string(id) + " is not in the vocabulary");
    text += bytes[id];
  }
  return text;
}

std::vector<int> toInts(const Tokens& ids) {
  return std::vector<int>(ids.begin(), ids.end());
}

Tokens fromInts(const std::vector<int>& ids) {
  Tokens out;
  out.reserve(ids.size());
  for (int id : ids) out.push_back(static_cast<uint16_t>(id));
  return out;
}

void saveMerges(const std::string& path, const std::vector<Merge>& merges) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot write " + path);
  for (const Merge& m : merges) out << m.a << ' ' << m.b << '\n';
}

std::vector<Merge> loadMerges(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<Merge> merges;
  int a, b;
  while (in >> a >> b) {
    const int next = 256 + static_cast<int>(merges.size());
    if (a < 0 || b < 0 || a >= next || b >= next || next >= kMaxVocab) {
      throw std::runtime_error("bad merge on line " + std::to_string(merges.size() + 1) + " of " + path);
    }
    merges.push_back({static_cast<uint16_t>(a), static_cast<uint16_t>(b)});
  }
  return merges;
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

void writeTokens(const std::string& path, const uint16_t* ids, size_t count) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  const size_t written = std::fwrite(ids, sizeof(uint16_t), count, f);   // x86 is little-endian
  std::fclose(f);
  if (written != count) throw std::runtime_error("short write to " + path);
}

Tokens readTokens(const std::string& path) {
  const std::string bytes = readFile(path);
  Tokens ids(bytes.size() / 2);
  for (size_t i = 0; i < ids.size(); ++i) {
    ids[i] = static_cast<uint16_t>(static_cast<unsigned char>(bytes[2 * i]) |
                                   (static_cast<unsigned char>(bytes[2 * i + 1]) << 8));
  }
  return ids;
}

}  // namespace tinyllm
