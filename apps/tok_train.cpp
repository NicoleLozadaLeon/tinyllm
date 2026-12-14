// Trains the BPE tokenizer and writes the merges.
//   ./build/tok_train --corpus corpus.txt --merges 768 --impl seq|mt|gpu [--threads 2] --out merges.txt
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "tinyllm/app_common.h"
#include "tinyllm/tokenizer.h"

using namespace tinyllm;

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const std::string text = readFile(args.get("corpus", "data/corpus.txt"));
    const int numMerges = args.getInt("merges", 768);
    const std::string impl = args.get("impl", "seq");
    const int threads = threadsFromArgs(args);

    const auto start = Clock::now();
    std::vector<Merge> merges;
    if (impl == "seq") {
      merges = trainBpe(text, numMerges);
    } else if (impl == "mt") {
      merges = trainBpeMt(text, numMerges, threads);
    } else if (impl == "gpu") {
      merges = trainBpeGpu(text, numMerges);
    } else {
      throw std::invalid_argument("--impl must be seq, mt or gpu");
    }
    const double ms = msSince(start);

    saveMerges(args.get("out", "merges.txt"), merges);
    const Tokens ids = encode(text, merges);
    std::printf("%s: %zu merges in %.1f ms (%zu bytes of text) -> %s\n", impl.c_str(), merges.size(), ms, text.size(),
                args.get("out", "merges.txt").c_str());
    std::printf("compression: %zu tokens, %.3f bytes per token\n", ids.size(),
                static_cast<double>(text.size()) / ids.size());
    for (size_t r = 0; r < merges.size() && r < 10; ++r) {
      std::printf("  merge %3zu: %4d %4d -> \"%s\"\n", r, merges[r].a, merges[r].b,
                  decode({static_cast<uint16_t>(256 + r)}, merges).c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tok_train: %s\n", e.what());
    return 1;
  }
}
