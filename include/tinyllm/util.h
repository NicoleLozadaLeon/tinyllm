#pragma once
// Small helpers shared by the apps and the tests: command-line options, timing, statistics, CSV.
#include <chrono>
#include <map>
#include <string>
#include <vector>

namespace tinyllm {

// --key value pairs; a --flag followed by another --option (or nothing) gets the value "1"
class Args {
 public:
  Args(int argc, char** argv);
  bool has(const std::string& key) const;
  std::string get(const std::string& key, const std::string& fallback) const;
  int getInt(const std::string& key, int fallback) const;
  double getDouble(const std::string& key, double fallback) const;
  std::vector<int> getInts(const std::string& key, const std::string& fallback) const;   // "32,128"
  std::vector<std::string> getList(const std::string& key, const std::string& fallback) const;

 private:
  std::map<std::string, std::string> values_;
};

std::vector<std::string> splitComma(const std::string& text);

struct Stats {
  double median = 0, min = 0, max = 0;
};
Stats statsOf(std::vector<double> values);

using Clock = std::chrono::steady_clock;
inline double msSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// One row per measured run. Every benchmark writes the same columns, so one script plots all.
// machine,impl,bench,case,size,threads,scope,run,value,unit
struct CsvRow {
  std::string machine, impl, bench, caseName, scope;
  long size = 0;
  int threads = 0;
  int run = 0;
  double value = 0;
  std::string unit = "ms";
};
void appendCsv(const std::string& path, const CsvRow& row);   // writes the header if the file is new

// One row per scenario case, in the columns of reference/bench_torch.py, so that
// tools/scoreboard.py can join both files by scenario and case.
void appendScoreboard(const std::string& path, const std::string& scenario, const std::string& caseName,
                      const std::string& mode, const Stats& s, const std::string& unit);

std::string machineName();   // $TINYLLM_MACHINE, or "local"

}  // namespace tinyllm
