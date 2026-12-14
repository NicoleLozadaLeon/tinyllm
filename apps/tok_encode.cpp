// Encodes the corpus and writes train.bin / val.bin (flat little-endian uint16, the last
// --val-frac of the tokens is validation, decision D04).
//   ./build/tok_encode --merges merges.txt --in corpus.txt --train train.bin --val val.bin --val-frac 0.1
#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "tinyllm/app_common.h"
#include "tinyllm/tokenizer.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const std::vector<Merge> merges = loadMerges(args.get("merges", "merges.txt"));
    const std::string text = readFile(args.get("in", "data/corpus.txt"));
    const std::string impl = args.get("impl", "mt");
    const double valFrac = args.getDouble("val-frac", 0.1);

    const auto start = Clock::now();
    const Tokens ids = impl == "seq" ? encode(text, merges)
                       : impl == "gpu" ? encodeGpu(text, merges)
                                       : encodeMt(text, merges, threadsFromArgs(args));
    const double ms = msSince(start);
    if (decode(ids, merges) != text) throw std::runtime_error("decode(encode(text)) != text");

    const size_t valCount = static_cast<size_t>(ids.size() * valFrac);
    const size_t trainCount = ids.size() - valCount;
    writeTokens(args.get("train", "train.bin"), ids.data(), trainCount);
    writeTokens(args.get("val", "val.bin"), ids.data() + trainCount, valCount);
    const int maxId = ids.empty() ? 0 : *std::max_element(ids.begin(), ids.end());
    std::printf("%s encode: %zu bytes -> %zu tokens in %.1f ms (%.2f MB/s), %.3f bytes/token, max id %d\n",
                impl.c_str(), text.size(), ids.size(), ms, text.size() / 1e3 / ms, double(text.size()) / ids.size(),
                maxId);
    std::printf("train %zu tokens, val %zu tokens (round trip OK)\n", trainCount, valCount);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tok_encode: %s\n", e.what());
    return 1;
  }
}
