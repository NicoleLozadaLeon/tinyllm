#include "tinyllm/util.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tinyllm {

Args::Args(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument " + key);
    key = key.substr(2);
    const bool hasValue = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
    values_[key] = hasValue ? argv[++i] : "1";
  }
}

bool Args::has(const std::string& key) const {
  return values_.count(key) > 0;
}

std::string Args::get(const std::string& key, const std::string& fallback) const {
  auto it = values_.find(key);
  return it == values_.end() ? fallback : it->second;
}

int Args::getInt(const std::string& key, int fallback) const {
  return has(key) ? std::stoi(get(key, "")) : fallback;
}

double Args::getDouble(const std::string& key, double fallback) const {
  return has(key) ? std::stod(get(key, "")) : fallback;
}

std::vector<std::string> splitComma(const std::string& text) {
  std::vector<std::string> parts;
  std::stringstream in(text);
  std::string part;
  while (std::getline(in, part, ',')) {
    if (!part.empty()) parts.push_back(part);
  }
  return parts;
}

std::vector<int> Args::getInts(const std::string& key, const std::string& fallback) const {
  std::vector<int> numbers;
  for (const std::string& part : splitComma(get(key, fallback))) numbers.push_back(std::stoi(part));
  return numbers;
}

std::vector<std::string> Args::getList(const std::string& key, const std::string& fallback) const {
  return splitComma(get(key, fallback));
}

Stats statsOf(std::vector<double> values) {
  Stats s;
  if (values.empty()) return s;
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  s.median = n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
  s.min = values.front();
  s.max = values.back();
  return s;
}

namespace {
bool fileIsEmpty(const std::string& path) {
  std::ifstream in(path);
  return !in.good() || in.peek() == std::ifstream::traits_type::eof();
}

std::string quoted(const std::string& text) {
  return "\"" + text + "\"";
}
}  // namespace

void appendCsv(const std::string& path, const CsvRow& r) {
  const bool header = fileIsEmpty(path);
  std::ofstream out(path, std::ios::app);
  if (!out) throw std::runtime_error("cannot write " + path);
  if (header) out << "machine,impl,bench,case,size,threads,scope,run,value,unit\n";
  out << r.machine << ',' << r.impl << ',' << r.bench << ',' << quoted(r.caseName) << ',' << r.size << ','
      << r.threads << ',' << r.scope << ',' << r.run << ',' << r.value << ',' << quoted(r.unit) << '\n';
}

void appendScoreboard(const std::string& path, const std::string& scenario, const std::string& caseName,
                      const std::string& mode, const Stats& s, const std::string& unit) {
  const bool header = fileIsEmpty(path);
  std::ofstream out(path, std::ios::app);
  if (!out) throw std::runtime_error("cannot write " + path);
  if (header) out << "scenario,case,mode,median,min,max,unit\n";
  out << scenario << ',' << quoted(caseName) << ',' << mode << ',' << s.median << ',' << s.min << ','
      << s.max << ',' << quoted(unit) << '\n';
}

std::string machineName() {
  const char* name = std::getenv("TINYLLM_MACHINE");
  return name && *name ? name : "local";
}

}  // namespace tinyllm
