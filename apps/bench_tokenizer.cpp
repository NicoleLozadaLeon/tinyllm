// Tokenizer (section 6.2.5): training with 256 / 512 / 768 merges and encode throughput of the
// whole corpus, on CPU-seq, CPU-mt and GPU. Also checks that the three learn the same merges.
//   ./build-gpu/bench_tokenizer --corpus data/corpus.txt --merges-list 256,512,768 --impls seq,mt,gpu \
//       --threads 2 --runs 3 --csv results/bench_tokenizer.csv [--scenario S6 --scoreboard ...]
#include <cstdio>
#include <exception>
#include <map>

#include "tinyllm/app_common.h"
#include "tinyllm/tokenizer.h"

using namespace tinyllm;

namespace {
bool sameMerges(const std::vector<Merge>& a, const std::vector<Merge>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].a != b[i].a || a[i].b != b[i].b) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const std::string text = readFile(args.get("corpus", "data/corpus.txt"));
    const int threads = threadsFromArgs(args);
    const int runs = args.getInt("runs", 3);
    const std::string csv = args.get("csv", "");
    const std::vector<std::string> impls = args.getList("impls", "seq,mt,gpu");
    const std::string label = std::to_string(text.size()) + " bytes";
    std::vector<Merge> lastMerges;

    for (int numMerges : args.getInts("merges-list", "256,512,768")) {
      std::map<std::string, std::vector<Merge>> learned;
      for (const std::string& impl : impls) {
        std::vector<double> times;
        for (int r = 0; r < runs; ++r) {
          const auto start = Clock::now();
          learned[impl] = impl == "seq" ? trainBpe(text, numMerges)
                          : impl == "mt" ? trainBpeMt(text, numMerges, threads)
                                         : trainBpeGpu(text, numMerges);
          const double ms = msSince(start);
          times.push_back(ms);
          if (!csv.empty()) {
            appendCsv(csv, {machineName(), "bpe-" + impl, "bpe-train", label, "total", numMerges,
                            impl == "mt" ? threads : 1, r, ms, "ms"});
          }
        }
        const Stats s = statsOf(times);
        std::printf("train %-3s %4d merges: median %10.1f ms (min %.1f, max %.1f, %d runs)\n", impl.c_str(), numMerges,
                    s.median, s.min, s.max, runs);
        if (args.has("scenario") && numMerges == 768) {
          appendScoreboard(args.get("scoreboard", "results/scoreboard_ours.csv"), args.get("scenario", "S6"),
                           "BPE 768 merges, " + label, "bpe-" + impl, s, "ms");
        }
      }
      const std::vector<Merge>& reference = learned.begin()->second;
      bool same = true;
      for (const auto& [impl, merges] : learned) same = same && sameMerges(merges, reference);
      std::printf("  %d merges: the implementations learned %s merges\n", numMerges, same ? "THE SAME" : "DIFFERENT");
      const Tokens ids = encode(text, reference);
      std::printf("  compression: %.3f bytes per token (%zu tokens)\n", double(text.size()) / ids.size(), ids.size());
      if (!csv.empty()) {
        appendCsv(csv, {machineName(), "bpe", "bpe-compression", label, "total", numMerges, 1, 0,
                        double(text.size()) / ids.size(), "bytes/token"});
      }
      lastMerges = reference;
    }

    for (const std::string& impl : impls) {   // encode of the whole corpus with the last merges
      std::vector<double> times;
      for (int r = 0; r < runs; ++r) {
        const auto start = Clock::now();
        const Tokens ids = impl == "seq" ? encode(text, lastMerges)
                           : impl == "mt" ? encodeMt(text, lastMerges, threads)
                                          : encodeGpu(text, lastMerges);
        const double ms = msSince(start);
        times.push_back(ms);
        if (!csv.empty()) {
          appendCsv(csv, {machineName(), "bpe-" + impl, "bpe-encode", label, "total",
                          static_cast<long>(lastMerges.size()), impl == "mt" ? threads : 1, r, ms, "ms"});
        }
      }
      const Stats s = statsOf(times);
      std::printf("encode %-3s: median %9.1f ms = %.2f MB/s\n", impl.c_str(), s.median, text.size() / 1e3 / s.median);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_tokenizer: %s\n", e.what());
    return 1;
  }
}
