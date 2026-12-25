// llm: generates tokens from a package of export.py, on the device. See USAGE.
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "llm.h"

namespace {

const char USAGE[] =
    "usage: llm generate --ids IDS | --ids-file FILE | --turns FILE\n"
    "                    [--max-new N] [--temperature T] [--seed S]\n"
    "                    [--stop IDS] [common options]\n"
    "       llm bench [--pp N,N] [--tg N,N] [--depth D] [--repeat R]\n"
    "                 [--temperature T] [--stream-decode] [common options]\n"
    "\n"
    "generate prints the reply's token ids as they come, then its speeds.\n"
    "  --ids IDS         the prompt, ids separated by commas or spaces\n"
    "  --ids-file FILE   the prompt from a file\n"
    "  --turns FILE      several prompts, one per line. Each reuses the "
    "context\n"
    "                    of the one before as far as it begins with it.\n"
    "  --max-new N       tokens per prompt (256)\n"
    "  --temperature T   0 for greedy decoding (0)\n"
    "  --seed S          of the sampling, below 16777216 (0)\n"
    "  --stop IDS        end the reply after one of these ids, at most 8\n"
    "bench times prompt processing and generation as bench.py does.\n"
    "  --pp N,N          prompt lengths, 0 for none (512,1024)\n"
    "  --tg N,N          generation lengths, 0 for none (128)\n"
    "  --depth D         positions of context before each test (0)\n"
    "  --repeat R        runs, of which the median counts (5)\n"
    "  --stream-decode   report each token during tg\n"
    "Common options:\n"
    "  --package DIR     the package (the directory of this program)\n"
    "  --bundle PATH     the bundle on this device (the path of the export)\n"
    "The first Ctrl-C ends the reply after the current step, the second the\n"
    "program.\n";

[[noreturn]] void usage_error(const std::string &message) {
  std::fprintf(stderr, "llm: %s\n\n%s", message.c_str(), USAGE);
  std::exit(2);
}

// ---- Ctrl-C ----
llm *open_model = nullptr;
volatile sig_atomic_t interrupted = 0;

void on_interrupt(int) {
  if (interrupted)
    _exit(130);
  interrupted = 1;
  llm_cancel(open_model);
}

void catch_interrupts(void (*handler)(int)) {
  struct sigaction action = {};
  action.sa_handler = handler;
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
}

// ---- arguments ----
long long parse_integer(const std::string &text, const char *what,
                        long long low, long long high) {
  char *end = nullptr;
  errno = 0;
  long long value = std::strtoll(text.c_str(), &end, 10);
  if (text.empty() || *end || errno || value < low || value > high)
    usage_error(std::string(what) + ": expected an integer from " +
                std::to_string(low) + " to " + std::to_string(high) +
                ", got '" + text + "'");
  return value;
}

double parse_real(const std::string &text, const char *what) {
  char *end = nullptr;
  double value = std::strtod(text.c_str(), &end);
  if (text.empty() || *end || !std::isfinite(value) || value < 0)
    usage_error(std::string(what) + ": expected a number from 0, got '" + text +
                "'");
  return value;
}

std::vector<int32_t> parse_list(const std::string &text, const char *what) {
  const char *separators = ", \t\r\n";
  std::vector<int32_t> out;
  for (size_t at = text.find_first_not_of(separators);
       at != std::string::npos;) {
    size_t end = std::min(text.find_first_of(separators, at), text.size());
    out.push_back(
        int32_t(parse_integer(text.substr(at, end - at), what, 0, INT32_MAX)));
    at = text.find_first_not_of(separators, end);
  }
  return out;
}

std::string read_file(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  std::string data((std::istreambuf_iterator<char>(file)),
                   std::istreambuf_iterator<char>());
  if (!file.is_open() || file.bad())
    usage_error("cannot read " + path);
  return data;
}

struct Options {
  std::string package, bundle;
  std::vector<std::vector<int32_t>> prompts;
  bool turns = false;
  long long max_new = 256;
  double temperature = 0;
  int32_t seed = 0;
  std::vector<int32_t> stops;
  std::vector<int32_t> pp = {512, 1024}, tg = {128};
  long long depth = 0;
  int repeat = 5;
  bool stream_decode = false;
};

std::string program_directory() {
  char path[PATH_MAX];
  ssize_t size = readlink("/proc/self/exe", path, sizeof(path));
  if (size <= 0 || size == ssize_t(sizeof(path)))
    return ".";
  std::string name(path, size_t(size));
  return name.substr(0, std::max<size_t>(name.rfind('/'), 1));
}

std::vector<int32_t> parse_lengths(const std::string &text, const char *what) {
  std::vector<int32_t> out = parse_list(text, what);
  out.erase(std::remove(out.begin(), out.end(), 0), out.end());
  return out;
}

Options parse(int argc, char **argv, bool bench) {
  Options o;
  int sources = 0;
  for (int i = 2; i < argc; ++i) {
    std::string name = argv[i];
    if (bench && name == "--stream-decode") {
      o.stream_decode = true;
      continue;
    }
    if (name == "--help" || name == "-h") {
      std::fputs(USAGE, stdout);
      std::exit(0);
    }
    if (name.rfind("--", 0) != 0)
      usage_error("unexpected argument '" + name + "'");
    if (++i == argc)
      usage_error(name + " is unknown or needs a value");
    const std::string value = argv[i];
    const char *what = argv[i - 1];
    if (name == "--package") {
      o.package = value;
    } else if (name == "--bundle") {
      o.bundle = value;
    } else if (name == "--temperature") {
      o.temperature = parse_real(value, what);
    } else if (bench && name == "--pp") {
      o.pp = parse_lengths(value, what);
    } else if (bench && name == "--tg") {
      o.tg = parse_lengths(value, what);
    } else if (bench && name == "--depth") {
      o.depth = parse_integer(value, what, 0, INT32_MAX);
    } else if (bench && name == "--repeat") {
      o.repeat = int(parse_integer(value, what, 1, 1000000));
    } else if (!bench && name == "--ids") {
      o.prompts = {parse_list(value, what)};
      ++sources;
    } else if (!bench && name == "--ids-file") {
      o.prompts = {parse_list(read_file(value), what)};
      ++sources;
    } else if (!bench && name == "--turns") {
      const std::string data = read_file(value);
      o.prompts.clear();
      for (size_t at = 0; at < data.size();) {
        size_t end = std::min(data.find('\n', at), data.size());
        std::vector<int32_t> prompt =
            parse_list(data.substr(at, end - at), what);
        if (!prompt.empty())
          o.prompts.push_back(prompt);
        at = end + 1;
      }
      o.turns = true;
      ++sources;
    } else if (!bench && name == "--max-new") {
      o.max_new = parse_integer(value, what, 1, INT32_MAX);
    } else if (!bench && name == "--seed") {
      o.seed = int32_t(parse_integer(value, what, 0, (1 << 24) - 1));
    } else if (!bench && name == "--stop") {
      o.stops = parse_list(value, what);
    } else {
      usage_error("unknown option " + name);
    }
  }
  if (!bench && sources != 1)
    usage_error("give one of --ids, --ids-file and --turns");
  if (!bench && (o.prompts.empty() || o.prompts[0].empty()))
    usage_error("the prompt is empty");
  if (bench && o.pp.empty() && o.tg.empty())
    usage_error("give a length for --pp or --tg");
  if (o.package.empty())
    o.package = program_directory();
  return o;
}

// ---- commands ----
double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int failed(int status) {
  if (status == LLM_CANCELLED)
    return 130;
  std::fprintf(stderr, "llm: %s\n", llm_error(open_model));
  return status == LLM_INVALID ? 2 : 1;
}

struct Reply {
  const std::vector<int32_t> *stops;
  long long shown;
};

int print_token(int32_t token, void *user) {
  Reply &reply = *static_cast<Reply *>(user);
  std::printf("%d ", token);
  std::fflush(stdout);
  // The stop token is not counted, as in generate.py.
  reply.shown += !std::count(reply.stops->begin(), reply.stops->end(), token);
  return interrupted;
}

int generate(const Options &o) {
  for (const std::vector<int32_t> &prompt : o.prompts) {
    if (interrupted)
      return 130;
    llm_request request = {};
    request.prompt = prompt.data();
    request.prompt_size = prompt.size();
    request.max_new = o.max_new;
    request.temperature = o.temperature;
    request.seed = o.seed;
    request.stops = o.stops.data();
    request.stop_count = o.stops.size();
    request.reuse = o.turns;
    Reply reply = {&o.stops, 0};
    llm_timings t = {};
    double start = now();
    int status = llm_generate(open_model, &request, print_token, &reply, &t);
    double wall = now() - start;
    if (status && status != LLM_CANCELLED)
      return failed(status);
    double speed =
        t.decode_seconds > 0 ? double(t.decode_steps) / t.decode_seconds : 0;
    std::printf("\n[prompt %zu tokens, prefill %.0f ms; %lld tokens, decode "
                "%lld steps at %.1f t/s; %.2f s in all]\n",
                prompt.size(), t.prefill_seconds * 1e3, reply.shown,
                static_cast<long long>(t.decode_steps), speed, wall);
    if (o.turns)
      std::printf("[%lld prompt tokens reused]\n",
                  static_cast<long long>(t.reused_tokens));
    std::fflush(stdout);
    if (status)
      return failed(status);
  }
  return 0;
}

int bench(const Options &o) {
  llm_info info;
  llm_get_info(open_model, &info);
  size_t longest = 1;
  for (int32_t n : o.pp)
    longest = std::max(longest, size_t(n));
  bool fits = o.depth + int64_t(longest) <= info.max_pos;
  for (int32_t n : o.tg)
    fits = fits && o.depth + n <= info.max_pos && n < info.max_tokens;
  if (!fits) {
    std::fprintf(stderr,
                 "llm: --depth plus each --pp or --tg must fit the context of "
                 "%d, and --tg must be below %d\n",
                 info.max_pos, info.max_tokens);
    return 2;
  }

  // The ids of bench.py: torch.manual_seed(0), then torch.randint(low, vocab).
  std::mt19937 random(0);
  uint32_t low = info.vocab > 1000 ? 1000 : 0;
  std::vector<int32_t> prompt(size_t(o.depth) + longest);
  for (int32_t &token : prompt)
    token = int32_t(random() % (uint32_t(info.vocab) - low) + low);
  int32_t start = std::max(info.bos, 0);
  size_t depth = size_t(o.depth);
  std::string at = depth ? " @ d" + std::to_string(depth) : "";

  auto measure = [&](const char *test, int32_t n, auto run) {
    std::vector<double> times;
    for (int i = 0; i < o.repeat; ++i) {
      if (interrupted)
        return 130;
      double seconds = 0;
      if (int status = run(&seconds))
        return failed(status);
      times.push_back(seconds);
    }
    std::sort(times.begin(), times.end());
    double s = (times[times.size() / 2] + times[(times.size() - 1) / 2]) / 2;
    std::printf("| %s%d%s | %.1f | %.1f |\n", test, n, at.c_str(), s * 1e3,
                n / s);
    std::fflush(stdout);
    return 0;
  };

  std::printf("| test | ms | t/s |\n|---|---:|---:|\n");
  for (int32_t n : o.pp)
    if (int status = measure("pp", n, [&](double *seconds) {
          return llm_measure_prefill(open_model, prompt.data(), depth,
                                     size_t(n), seconds);
        }))
      return status;
  for (int32_t n : o.tg)
    if (int status = measure("tg", n, [&](double *seconds) {
          return llm_measure_decode(open_model, prompt.data(), depth, start,
                                    size_t(n), o.temperature, o.stream_decode,
                                    seconds);
        }))
      return status;
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::string command = argc > 1 ? argv[1] : "";
  if (command == "--help" || command == "-h") {
    std::fputs(USAGE, stdout);
    return 0;
  }
  if (command != "generate" && command != "bench")
    usage_error("expected generate or bench");
  const Options o = parse(argc, argv, command == "bench");

  char error[1200];
  double start = now();
  open_model =
      llm_open(o.package.c_str(), o.bundle.empty() ? nullptr : o.bundle.c_str(),
               error, sizeof(error));
  if (!open_model) {
    std::fprintf(stderr, "llm: %s\n", error);
    return 1;
  }
  std::fprintf(stderr, "[session ready in %.0f s]\n", now() - start);
  catch_interrupts(on_interrupt);
  int status = command == "bench" ? bench(o) : generate(o);
  catch_interrupts(SIG_DFL);
  if (llm_close(open_model, error, sizeof(error))) {
    std::fprintf(stderr, "llm: close: %s\n", error);
    status = status ? status : 1;
  }
  return status;
}
