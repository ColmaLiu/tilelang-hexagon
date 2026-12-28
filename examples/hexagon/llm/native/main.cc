// llm: generates text and tokens from a package of export.py, on the device.
// See USAGE.
#include <poll.h>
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
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "llm.h"

namespace {

const char USAGE[] =
    "usage: llm generate --prompt TEXT | --chat | --ids IDS | --ids-file FILE\n"
    "                    | --turns FILE\n"
    "                    [--system TEXT] [--no-think] [--show-ids]\n"
    "                    [--max-new N] [--temperature T] [--seed S]\n"
    "                    [--stop IDS] [common options]\n"
    "       llm bench [--pp N,N] [--tg N,N] [--depth D] [--repeat R]\n"
    "                 [--temperature T] [--stream-decode] [common options]\n"
    "\n"
    "generate prints the reply as it comes, then its speeds. With text:\n"
    "  --prompt TEXT     a message to answer, from a fresh conversation "
    "(repeats)\n"
    "  --chat            a conversation from stdin, a turn a line\n"
    "  --system TEXT     a system message\n"
    "  --no-think        ask a model that thinks first for the answer alone\n"
    "  --show-ids        print the ids of the prompt and the reply as well\n"
    "With token ids in and out:\n"
    "  --ids IDS         the prompt, ids separated by commas or spaces\n"
    "  --ids-file FILE   the prompt from a file\n"
    "  --turns FILE      several prompts, one per line. Each reuses the "
    "context\n"
    "                    of the one before as far as it begins with it.\n"
    "With either:\n"
    "  --max-new N       tokens per prompt (256)\n"
    "  --temperature T   0 for greedy decoding (0)\n"
    "  --seed S          of the sampling, below 16777216 (0)\n"
    "  --stop IDS        end the reply after one of these ids, at most 8\n"
    "                    (the model's with text, none with ids)\n"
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
    "program. A --chat goes on after the first.\n";

[[noreturn]] void usage_error(const std::string &message) {
  std::fprintf(stderr, "llm: %s\n\n%s", message.c_str(), USAGE);
  std::exit(2);
}

// ---- Ctrl-C ----
llm *open_model = nullptr;
volatile sig_atomic_t interrupted = 0;

void on_interrupt(int signal) {
  if (interrupted)
    _exit(130);
  interrupted = signal;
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
  std::vector<std::string> texts; // of --prompt
  bool chat = false, think = true, show_ids = false;
  std::string system;
  bool stop_given = false;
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
  const char *text_option = nullptr;
  for (int i = 2; i < argc; ++i) {
    std::string name = argv[i];
    if (bench && name == "--stream-decode") {
      o.stream_decode = true;
      continue;
    }
    if (!bench && name == "--chat") {
      sources += !o.chat;
      o.chat = true;
      continue;
    }
    if (!bench && (name == "--no-think" || name == "--show-ids")) {
      (name == "--no-think" ? o.think : o.show_ids) = name == "--show-ids";
      text_option = argv[i];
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
    } else if (!bench && name == "--prompt") {
      sources += o.texts.empty();
      o.texts.push_back(value);
    } else if (!bench && name == "--system") {
      o.system = value;
      text_option = what;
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
      o.stop_given = true;
    } else {
      usage_error("unknown option " + name);
    }
  }
  if (!bench && sources != 1)
    usage_error("give one of --prompt, --chat, --ids, --ids-file and --turns");
  bool text = o.chat || !o.texts.empty();
  if (text_option && !text)
    usage_error(std::string(text_option) + " needs --prompt or --chat");
  if (!bench && !text && (o.prompts.empty() || o.prompts[0].empty()))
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

llm_request make_request(const Options &o, const std::vector<int32_t> &prompt,
                         const std::vector<int32_t> &stops, bool reuse) {
  llm_request request = {};
  request.prompt = prompt.data();
  request.prompt_size = prompt.size();
  request.max_new = o.max_new;
  request.temperature = o.temperature;
  request.seed = o.seed;
  request.stops = stops.data();
  request.stop_count = stops.size();
  request.reuse = reuse;
  return request;
}

// `shown` does not count the stop token, as in generate.py.
void print_speeds(size_t prompt, size_t shown, const llm_timings &t,
                  double wall) {
  double speed =
      t.decode_seconds > 0 ? double(t.decode_steps) / t.decode_seconds : 0;
  std::printf("\n[prompt %zu tokens, prefill %.0f ms; %zu tokens, decode "
              "%lld steps at %.1f t/s; %.2f s in all]\n",
              prompt, t.prefill_seconds * 1e3, shown,
              static_cast<long long>(t.decode_steps), speed, wall);
}

struct Reply {
  const std::vector<int32_t> &stops;
  llm_text_stream *stream;  // NULL to print ids
  std::vector<int32_t> ids; // without the stop token
  std::string text;
};

int print_token(int32_t token, void *user) {
  Reply &reply = *static_cast<Reply *>(user);
  bool stop = std::count(reply.stops.begin(), reply.stops.end(), token) != 0;
  if (!stop)
    reply.ids.push_back(token);
  if (!reply.stream) {
    std::printf("%d ", token);
  } else if (!stop) {
    size_t size = 0;
    const char *added = llm_text_stream_add(reply.stream, &token, 1, &size);
    if (!added)
      return 1;
    reply.text.append(added, size);
    std::fwrite(added, 1, size, stdout);
  }
  std::fflush(stdout);
  return interrupted;
}

int generate_ids(const Options &o) {
  for (const std::vector<int32_t> &prompt : o.prompts) {
    if (interrupted)
      return 130;
    llm_request request = make_request(o, prompt, o.stops, o.turns);
    Reply reply = {o.stops, nullptr, {}, ""};
    llm_timings t = {};
    double start = now();
    int status = llm_generate(open_model, &request, print_token, &reply, &t);
    if (status && status != LLM_CANCELLED)
      return failed(status);
    print_speeds(prompt.size(), reply.ids.size(), t, now() - start);
    if (o.turns)
      std::printf("[%lld prompt tokens reused]\n",
                  static_cast<long long>(t.reused_tokens));
    std::fflush(stdout);
    if (status)
      return failed(status);
  }
  return 0;
}

// ---- text ----
struct Message {
  llm_role role;
  std::string content;
};

struct Conversation {
  const Options &o;
  const llm_text *text;
  llm_text_stream *stream;
  std::vector<int32_t> stops;
  std::vector<Message> messages;
  std::vector<int32_t> prompt; // of the messages, by encode()
};

// Encodes the messages. False, with a message, for a prompt that does not fit.
bool encode(Conversation &c) {
  std::vector<llm_message> messages;
  for (const Message &m : c.messages)
    messages.push_back({m.role, m.content.data(), m.content.size()});
  auto ids = [&] {
    return llm_encode_chat(c.text, messages.data(), messages.size(), c.o.think,
                           c.prompt.data(), c.prompt.size());
  };
  int64_t size = ids();
  if (size > int64_t(c.prompt.size())) {
    c.prompt.resize(size_t(size));
    size = ids();
  }
  if (size < 0) {
    std::fprintf(stderr, "llm: cannot encode the prompt\n");
    return false;
  }
  c.prompt.resize(size_t(size));
  llm_text_info info;
  llm_text_get_info(c.text, &info);
  if (size - 1 + c.o.max_new <= info.max_pos)
    return true;
  std::fprintf(stderr,
               "llm: the prompt has %lld tokens. With --max-new %lld it must "
               "fit the context of %d\n",
               static_cast<long long>(size), c.o.max_new, info.max_pos);
  return false;
}

void print_ids(const char *what, const std::vector<int32_t> &ids) {
  std::printf("%s [", what);
  for (size_t i = 0; i < ids.size(); ++i)
    std::printf(i ? ", %d" : "%d", ids[i]);
  std::printf("]\n");
}

// Prints the reply to the encoded prompt as generate.py does, and adds it to
// the messages. Returns an llm_status.
int answer(Conversation &c, bool reuse) {
  llm_request request = make_request(c.o, c.prompt, c.stops, reuse);
  Reply reply = {c.stops, c.stream, {}, ""};
  llm_timings t = {};
  double start = now();
  int status = llm_generate(open_model, &request, print_token, &reply, &t);
  double wall = now() - start;
  size_t size = 0;
  // Bytes that never became a character are not shown, but the next turn has
  // them as U+FFFD, as in generate.py.
  const char *rest = llm_text_stream_finish(c.stream, &size);
  if (rest)
    reply.text.append(rest, size);
  if (status && status != LLM_CANCELLED)
    return status;
  print_speeds(c.prompt.size(), reply.ids.size(), t, wall);
  if (c.o.show_ids) {
    print_ids("prompt IDs", c.prompt);
    print_ids("reply IDs", reply.ids);
  }
  std::fflush(stdout);
  if (status && reply.ids.empty())
    c.messages.pop_back(); // the question has no answer to go with it
  else
    c.messages.push_back({LLM_ASSISTANT, reply.text});
  return status;
}

// Removes white space from both ends, as Python's str.strip().
std::string strip(const std::string &line) {
  static const char *const SPACES[] = {"\t",           "\n",
                                       "\v",           "\f",
                                       "\r",           "\x1c",
                                       "\x1d",         "\x1e",
                                       "\x1f",         " ",
                                       "\xc2\x85",     "\xc2\xa0",
                                       "\xe1\x9a\x80", "\xe2\x80\x80",
                                       "\xe2\x80\x81", "\xe2\x80\x82",
                                       "\xe2\x80\x83", "\xe2\x80\x84",
                                       "\xe2\x80\x85", "\xe2\x80\x86",
                                       "\xe2\x80\x87", "\xe2\x80\x88",
                                       "\xe2\x80\x89", "\xe2\x80\x8a",
                                       "\xe2\x80\xa8", "\xe2\x80\xa9",
                                       "\xe2\x80\xaf", "\xe2\x81\x9f",
                                       "\xe3\x80\x80"};
  size_t start = 0, end = line.size();
  for (bool found = true; found;) {
    found = false;
    for (const char *space : SPACES) {
      size_t size = std::strlen(space);
      if (end - start >= size && !line.compare(start, size, space)) {
        start += size;
        found = true;
      }
      if (end - start >= size && !line.compare(end - size, size, space)) {
        end -= size;
        found = true;
      }
    }
  }
  return line.substr(start, end - start);
}

// Lines of stdin, which end with \n, \r\n or \r. A signal ends the wait.
class Input {
public:
  // False at the end, or once a signal has arrived.
  bool line(std::string *out) {
    for (;;) {
      size_t end = data_.find_first_of("\r\n", from_);
      // Whether a \n follows a \r at the end of the data is not known yet, but
      // the line is complete. The \n then ends an empty line, which is skipped.
      if (end != std::string::npos || (closed_ && !data_.empty())) {
        end = std::min(end, data_.size());
        *out = data_.substr(0, end);
        data_.erase(0, end + 1);
        from_ = 0;
        return true;
      }
      if (closed_ || !read_more())
        return false;
    }
  }

private:
  bool read_more() {
    from_ = data_.size();
    // The signals are blocked except in ppoll, so none is missed before it.
    sigset_t blocked, before;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGINT);
    sigaddset(&blocked, SIGTERM);
    sigprocmask(SIG_BLOCK, &blocked, &before);
    pollfd input = {STDIN_FILENO, POLLIN, 0};
    int ready = 0;
    while (!interrupted && ready <= 0) {
      ready = ppoll(&input, 1, nullptr, &before);
      if (ready < 0 && errno != EINTR)
        break;
    }
    sigprocmask(SIG_SETMASK, &before, nullptr);
    if (interrupted)
      return false;
    char buffer[4096];
    ssize_t size = read(STDIN_FILENO, buffer, sizeof(buffer));
    if (size < 0 && errno == EINTR)
      return true;
    if (size > 0)
      data_.append(buffer, size_t(size));
    else
      closed_ = true;
    return true;
  }
  std::string data_;
  size_t from_ = 0; // no line ends before
  bool closed_ = false;
};

int chat(Conversation &c) {
  Input input;
  const bool terminal = isatty(STDIN_FILENO);
  for (std::string line;;) {
    if (terminal)
      std::fprintf(stderr, "> ");
    if (!input.line(&line))
      return interrupted ? 130 : 0;
    line = strip(line);
    if (line.empty())
      continue;
    c.messages.push_back({LLM_USER, line});
    if (!encode(c))
      return 2;
    int status = answer(c, true);
    if (status && status != LLM_CANCELLED)
      return failed(status);
    // Ctrl-C ended this reply only.
    if (interrupted == SIGINT)
      interrupted = 0;
    if (interrupted)
      return 130;
  }
}

int generate_text(Conversation &c,
                  const std::vector<std::vector<int32_t>> &prompts) {
  if (c.o.chat)
    return chat(c);
  for (size_t i = 0; i < prompts.size(); ++i) {
    if (interrupted)
      return 130;
    std::printf("> %s\n", c.o.texts[i].c_str());
    c.prompt = prompts[i];
    if (int status = answer(c, false))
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

int run(const Options &o, bool bench_only, Conversation *conversation,
        const std::vector<std::vector<int32_t>> &prompts) {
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
  int status = bench_only     ? bench(o)
               : conversation ? generate_text(*conversation, prompts)
                              : generate_ids(o);
  catch_interrupts(SIG_DFL);
  if (llm_close(open_model, error, sizeof(error))) {
    std::fprintf(stderr, "llm: close: %s\n", error);
    status = status ? status : 1;
  }
  return status;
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

  if (!o.chat && o.texts.empty())
    return run(o, command == "bench", nullptr, {});

  char error[1200];
  std::unique_ptr<llm_text, void (*)(llm_text *)> text(
      llm_text_open(o.package.c_str(), error, sizeof(error)), llm_text_close);
  if (!text) {
    std::fprintf(stderr, "llm: %s\n", error);
    return 1;
  }
  std::unique_ptr<llm_text_stream, void (*)(llm_text_stream *)> stream(
      llm_text_stream_open(text.get()), llm_text_stream_close);
  if (!stream) {
    std::fprintf(stderr, "llm: out of memory\n");
    return 1;
  }
  Conversation conversation = {o, text.get(), stream.get(), o.stops, {}, {}};
  if (!o.stop_given) {
    llm_text_info info;
    llm_text_get_info(text.get(), &info);
    conversation.stops.assign(info.stops, info.stops + info.stop_count);
  }
  if (!o.system.empty())
    conversation.messages.push_back({LLM_SYSTEM, o.system});
  // Every fixed prompt is checked before the model loads.
  std::vector<std::vector<int32_t>> prompts;
  for (const std::string &prompt : o.texts) {
    conversation.messages.push_back({LLM_USER, prompt});
    if (!encode(conversation))
      return 2;
    prompts.push_back(conversation.prompt);
    conversation.messages.pop_back();
  }
  return run(o, false, &conversation, prompts);
}
