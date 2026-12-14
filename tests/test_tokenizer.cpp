// Tokenizer: edge cases, round trip, and the same merges / ids on CPU-seq, CPU-mt and GPU.
// With TINYLLM_CORPUS=path it also checks the whole corpus with 768 merges (slow on the emulation).
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "tinyllm/engine.h"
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

std::string sampleText() {
  const std::string sentences[] = {
      "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que vivía un hidalgo. ",
      "Rocinante y el rucio caminaban    despacio; aaaa aaaaa abab --- ---- ",
      "¿Quién es aquel caballero? —dijo Sancho—. ¡Señor, que son molinos de viento! ",
      "Dulcinea del Toboso, 1605 y 1615: años y años, ñandú, pingüino, café. "};
  std::string text;
  for (int i = 0; i < 40; ++i) text += sentences[i % 4] + std::to_string(i * 37) + "\n";
  return text;
}

void checkEdgeCases() {
  const Tokens aaaa = bytesOf("aaaa"), aaaaa = bytesOf("aaaaa"), abab = bytesOf("abab");
  check::expect(applyMerge(aaaa, 'a', 'a', 256) == Tokens({256, 256}), "applyMerge(aaaa, (a,a)) = [256 256]");
  check::expect(applyMerge(aaaaa, 'a', 'a', 256) == Tokens({256, 256, 'a'}), "applyMerge(aaaaa, (a,a)) = [256 256 a]");
  check::expect(applyMerge(abab, 'a', 'b', 256) == Tokens({256, 256}), "applyMerge(abab, (a,b)) = [256 256]");
  check::expect(trainBpe("", 10).empty(), "empty text: no merges");
  check::expect(trainBpe("x", 10).empty(), "one byte: no merges");
  check::expect(encode("", {}).empty() && decode({}, {}).empty(), "empty encode / decode");

  for (int threads : {1, 2, 3}) {
    for (const char* text : {"aaaa", "aaaaa", "aaaaaaa", "abababab", "aabaabaab"}) {
      check::expect(sameMerges(trainBpe(text, 5), trainBpeMt(text, 5, threads)),
                    std::string("CPU-mt = CPU-seq on \"") + text + "\", " + std::to_string(threads) + " threads");
    }
  }
  for (const char* text : {"aaaa", "aaaaa", "aaaaaaa", "abababab"}) {
    check::expect(sameMerges(trainBpe(text, 5), trainBpeGpu(text, 5)), std::string("GPU = CPU-seq on \"") + text + "\"");
  }
}

void checkText(const std::string& text, int numMerges, bool withGpu) {
  const std::string tag = " (" + std::to_string(text.size()) + " bytes, " + std::to_string(numMerges) + " merges)";
  const std::vector<Merge> seq = trainBpe(text, numMerges);
  check::expect(static_cast<int>(seq.size()) == numMerges, "learned every merge" + tag);
  for (int threads : {1, 2, 4}) {
    check::expect(sameMerges(seq, trainBpeMt(text, numMerges, threads)),
                  "CPU-mt merges = CPU-seq merges, " + std::to_string(threads) + " threads" + tag);
  }
  if (withGpu) check::expect(sameMerges(seq, trainBpeGpu(text, numMerges)), "GPU merges = CPU-seq merges" + tag);

  const Tokens ids = encode(text, seq);
  check::expect(decode(ids, seq) == text, "decode(encode(text)) == text" + tag);
  check::expect(encodeMt(text, seq, 3) == ids, "encodeMt = encode" + tag);
  if (withGpu) check::expect(encodeGpu(text, seq) == ids, "encodeGpu = encode" + tag);
  bool inRange = true;
  for (uint16_t id : ids) inRange = inRange && id < 256 + seq.size();
  check::expect(inRange, "every id < 256 + merges" + tag);

  const std::string path = "test_merges.tmp";
  saveMerges(path, seq);
  check::expect(sameMerges(loadMerges(path), seq), "saveMerges / loadMerges round trip" + tag);
  std::remove(path.c_str());
}

}  // namespace

int main() {
  std::printf("GPU backend: %s\n", gpuIsEmulated() ? "CPU emulation" : gpuName().c_str());
  checkEdgeCases();
  checkText(sampleText(), gpuIsEmulated() ? 30 : 200, true);
  const char* corpus = std::getenv("TINYLLM_CORPUS");
  if (corpus && std::ifstream(corpus)) {
    checkText(readFile(corpus), 768, !gpuIsEmulated());
  } else {
    std::printf("SKIP  whole corpus (set TINYLLM_CORPUS to an existing corpus.txt)\n");
  }
  return check::failures();
}
