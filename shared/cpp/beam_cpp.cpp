// C++ port of the beam search in src/shared/decode/beam.py and the KenLM adapter in
// decode/wlm.py, built as the module `shared.decode.beam_cpp` (build.sh next to this file).
// The Python search stays the readable reference and writes the golden case; this is the one
// training and the board run, about 7x faster on the board's A53s.
//
// Same algorithm and the same order of floating-point operations as the Python search (built
// with -ffp-contract=off so no multiply-add is fused), so it returns the same N-best with the
// same scores: tests/test_beam_cpp.py holds it to golden/decode/. KenLM is compiled in and
// called directly. The CM stays a Python object behind the CharLM interface (start / step),
// called once per frame for the new prefixes, as the fabric driver will be.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lm/enumerate_vocab.hh"
#include "lm/model.hh"

namespace py = pybind11;

namespace {

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
// shared/vocab.py: blank, A-Z, space, apostrophe, EOS. The blank and EOS aren't characters,
// so they are placeholders here. tests/test_beam_cpp.py holds this to vocab.py.
constexpr char CHARS[] = "_ABCDEFGHIJKLMNOPQRSTUVWXYZ '$";
constexpr int BLANK_IDX = 0;
constexpr int EOS_IDX = 29;
constexpr int FIRST_CHAR = 1, LAST_CHAR = 28;  // what a prefix can be extended by
constexpr char SPACE = ' ';
constexpr double OOV_PENALTY = -10.0;  // log10, as in wlm.py
const double LN10 = std::log(10.0);

// A character's vocab index, the inverse of CHARS over FIRST_CHAR..LAST_CHAR.
int char_index(char ch) {
  static const auto table = [] {
    std::array<int, 256> t{};
    for (int c = FIRST_CHAR; c <= LAST_CHAR; ++c) t[static_cast<unsigned char>(CHARS[c])] = c;
    return t;
  }();
  return table[static_cast<unsigned char>(ch)];
}

// The model's words as KenLM loads them (without <s>, </s>, <unk>), sorted: wlm._unigrams.
// It reports them from an ARPA file and from a binary one built with its vocab (the default).
class Words : public lm::EnumerateVocab {
 public:
  void Add(lm::WordIndex, const StringPiece& str) override {
    if (str.size() && str.data()[0] != '<') words.emplace_back(str.data(), str.size());
  }
  std::vector<std::string> words;
};

std::unique_ptr<lm::base::Model> load(const std::string& path, Words* words) {
  lm::ngram::Config config;
  config.enumerate_vocab = words;
  std::unique_ptr<lm::base::Model> model(lm::ngram::LoadVirtual(path.c_str(), config));
  std::sort(words->words.begin(), words->words.end());
  if (words->words.empty()) throw std::runtime_error(path + ": no vocab (a binary built with -v?)");
  return model;
}

// wlm.KenLM: an ARPA or KenLM binary model scoring one word at a time, in natural log.
class WordLM {
 public:
  explicit WordLM(const std::string& path) : model_(load(path, &words_)) {}

  lm::ngram::State start() const {
    lm::ngram::State s;
    model_->BeginSentenceWrite(&s);
    return s;
  }

  // Natural-log prob of `word` after `in`; `out` gets the state after it.
  double score(const lm::ngram::State& in, std::string_view word, lm::ngram::State* out) const {
    lm::WordIndex w = model_->BaseVocabulary().Index(StringPiece(word.data(), word.size()));
    double logp = model_->BaseScore(&in, w, out);
    if (w == 0) logp += OOV_PENALTY;
    return logp * LN10;
  }

  double end(const lm::ngram::State& in) const {
    lm::ngram::State out;
    return model_->BaseScore(&in, model_->BaseVocabulary().Index("</s>"), &out) * LN10;
  }

  bool is_prefix(std::string_view text) const {
    const std::vector<std::string>& w = words_.words;
    auto it = std::lower_bound(w.begin(), w.end(), text,
                               [](const std::string& a, std::string_view b) { return std::string_view(a) < b; });
    return it != w.end() && std::string_view(*it).substr(0, text.size()) == text;
  }

  double oov_penalty() const { return OOV_PENALTY * LN10; }

 private:
  Words words_;  // before model_, which load() fills it while building
  std::unique_ptr<lm::base::Model> model_;
};

struct Config {
  size_t beam;
  double alpha, beta, gamma, prune;
};

// FNV-1a over a prefix's text, extended a character at a time, so a child's hash comes from
// its parent's in one step instead of rereading the whole text.
constexpr uint64_t FNV_BASIS = 14695981039346656037ull, FNV_PRIME = 1099511628211ull;
uint64_t hash_after(uint64_t h, char ch) { return (h ^ static_cast<unsigned char>(ch)) * FNV_PRIME; }

struct Prefix {
  std::string text;
  uint64_t hash = FNV_BASIS;  // of text
  double lm = 0.0;
  size_t word_start = 0;
  lm::ngram::State wstate;
  py::object cstate;
  std::vector<double> clogp;  // empty until the CM has stepped this prefix
  std::shared_ptr<Prefix> parent;
  int ch = 0;
};
using PrefixPtr = std::shared_ptr<Prefix>;

// A beam (or the next one being built): entries in insertion order, plus an open-addressing
// index on their prefixes' hashes. `reset` sizes it for the most entries it will get, so the
// entries never move while the search holds pointers to them, and a beam's storage is reused
// from frame to frame instead of allocated.
struct Entry {
  double p_b, p_nb;
  PrefixPtr pre;
};
struct Beam {
  std::vector<Entry> entries;
  std::vector<int32_t> slots;  // an entry's position, or -1
  size_t mask = 0;

  void reset(size_t max_entries) {
    entries.clear();
    entries.reserve(max_entries);
    size_t cap = 16;
    while (cap < 2 * max_entries) cap <<= 1;
    slots.assign(cap, -1);
    mask = cap - 1;
  }
  // The entry whose prefix has hash `h` and a text `same` accepts.
  template <typename Same>
  Entry* find(uint64_t h, Same same) {
    for (size_t i = h & mask; slots[i] >= 0; i = (i + 1) & mask) {
      Entry& e = entries[slots[i]];
      if (e.pre->hash == h && same(e.pre->text)) return &e;
    }
    return nullptr;
  }
  Entry& add(PrefixPtr pre) {
    size_t i = pre->hash & mask;
    while (slots[i] >= 0) i = (i + 1) & mask;
    slots[i] = static_cast<int32_t>(entries.size());
    entries.push_back({NEG_INF, NEG_INF, std::move(pre)});
    return entries.back();
  }
};

double logadd(double a, double b) {
  if (a < b) std::swap(a, b);
  if (b == NEG_INF) return a;
  return a + std::log1p(std::exp(b - a));
}

std::vector<double> as_row(const py::handle& logp) {
  auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(logp);
  return std::vector<double>(a.data(), a.data() + a.size());
}

// `h` is the new text's hash, hash_after(pre->hash, CHARS[c]).
PrefixPtr extend(const PrefixPtr& pre, int c, uint64_t h, const Config& cfg, const WordLM* wlm) {
  char ch = CHARS[c];
  auto out = std::make_shared<Prefix>();
  out->text = pre->text + ch;
  out->hash = h;
  double lm = pre->lm;
  if (!pre->clogp.empty()) lm += cfg.alpha * pre->clogp[c];
  out->wstate = pre->wstate;
  out->word_start = pre->word_start;
  if (ch == SPACE) {
    lm += cfg.gamma;
    if (wlm) {
      std::string_view word = std::string_view(pre->text).substr(pre->word_start);
      double logp = wlm->score(pre->wstate, word, &out->wstate);
      lm += cfg.beta * logp;
    }
    out->word_start = pre->text.size() + 1;
  } else if (wlm && !wlm->is_prefix(std::string_view(out->text).substr(pre->word_start))) {
    lm += cfg.beta * wlm->oov_penalty();
  }
  out->lm = lm;
  if (!pre->clogp.empty()) out->parent = pre;
  out->ch = c;
  return out;
}

void advance_cm(const py::object& cm, const Beam& beam) {
  std::vector<Prefix*> todo;
  for (const Entry& e : beam.entries)
    if (e.pre->clogp.empty()) todo.push_back(e.pre.get());
  if (todo.empty()) return;
  py::list states, chars;
  for (Prefix* p : todo) {
    states.append(p->parent->cstate);
    chars.append(p->ch);
  }
  py::tuple res = cm.attr("step")(states, chars);
  py::list new_states = res[0];
  auto logps = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(res[1]);
  size_t v = logps.shape(1);
  for (size_t n = 0; n < todo.size(); ++n) {
    todo[n]->cstate = new_states[n];
    todo[n]->clogp.assign(logps.data() + n * v, logps.data() + (n + 1) * v);
    todo[n]->parent.reset();
  }
}

double finish(const Prefix& pre, const Config& cfg, const WordLM* wlm) {
  double lm = 0.0;
  if (!pre.clogp.empty()) lm += cfg.alpha * pre.clogp[EOS_IDX];
  std::string_view word = std::string_view(pre.text).substr(pre.word_start);
  if (!word.empty()) lm += cfg.gamma;
  if (wlm) {
    lm::ngram::State state = pre.wstate, out;
    if (!word.empty()) {
      double logp = wlm->score(state, word, &out);
      state = out;
      lm += cfg.beta * logp;
    }
    lm += cfg.beta * wlm->end(state);
  }
  return lm;
}

std::vector<std::pair<std::string, double>> beam_search(
    py::array_t<double, py::array::c_style | py::array::forcecast> logp, const py::object& py_cfg,
    const py::object& cm, const WordLM* wlm) {
  Config cfg{py_cfg.attr("beam").cast<size_t>(), py_cfg.attr("alpha").cast<double>(),
             py_cfg.attr("beta").cast<double>(), py_cfg.attr("gamma").cast<double>(),
             py_cfg.attr("prune").cast<double>()};
  bool use_cm = !cm.is_none();
  auto root = std::make_shared<Prefix>();
  if (wlm) root->wstate = wlm->start();
  if (use_cm) {
    py::tuple s = cm.attr("start")();
    root->cstate = s[0];
    root->clogp = as_row(s[1]);
  }
  Beam beam, nxt, kept;  // reused every frame
  beam.reset(1);
  beam.add(std::move(root)).p_b = 0.0;  // so the root's CM state goes when the beam drops it

  size_t n_frames = logp.shape(0), v = logp.shape(1);
  std::vector<int> chars;
  std::vector<size_t> order;
  std::vector<double> keys;
  for (size_t t = 0; t < n_frames; ++t) {
    const double* row = logp.data() + t * v;
    double blank = row[BLANK_IDX];
    chars.clear();
    for (int c = FIRST_CHAR; c <= LAST_CHAR; ++c)
      if (row[c] >= cfg.prune) chars.push_back(c);
    nxt.reset(beam.entries.size() * (chars.size() + 1));
    for (const Entry& e : beam.entries) {
      const std::string& text = e.pre->text;
      double p = logadd(e.p_b, e.p_nb);
      // Blank, or the last character again: the prefix stays as it is.
      Entry* entry = nxt.find(e.pre->hash, [&](const std::string& s) { return s == text; });
      if (!entry) entry = &nxt.add(e.pre);
      entry->p_b = logadd(entry->p_b, p + blank);
      if (!text.empty()) entry->p_nb = logadd(entry->p_nb, e.p_nb + row[char_index(text.back())]);
      // A new character. Repeating the last one needs a blank in between.
      for (int c : chars) {
        char ch = CHARS[c];
        if (ch == SPACE && (text.empty() || text.back() == SPACE)) continue;
        // text + ch, matched without building it.
        uint64_t h = hash_after(e.pre->hash, ch);
        auto is_next = [&](const std::string& s) {
          return s.size() == text.size() + 1 && s.back() == ch && s.compare(0, text.size(), text) == 0;
        };
        entry = nxt.find(h, is_next);
        if (!entry) {
          Entry* old = beam.find(h, is_next);
          entry = &nxt.add(old ? old->pre : extend(e.pre, c, h, cfg, wlm));
        }
        double from_p = !text.empty() && text.back() == ch ? e.p_b : p;
        entry->p_nb = logadd(entry->p_nb, from_p + row[c]);
      }
    }
    // heapq.nlargest: the top `beam` by score, ties in insertion order. Breaking ties by
    // position makes the order total, so partial_sort picks exactly what a stable sort would.
    keys.resize(nxt.entries.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      const Entry& e = nxt.entries[i];
      keys[i] = logadd(e.p_b, e.p_nb) + e.pre->lm;
    }
    order.resize(keys.size());
    std::iota(order.begin(), order.end(), 0);
    size_t k = std::min(order.size(), cfg.beam);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](size_t a, size_t b) {
      return keys[a] > keys[b] || (keys[a] == keys[b] && a < b);
    });
    kept.reset(k);
    for (size_t j = 0; j < k; ++j) {
      Entry& src = nxt.entries[order[j]];
      Entry& dst = kept.add(std::move(src.pre));
      dst.p_b = src.p_b;
      dst.p_nb = src.p_nb;
    }
    std::swap(beam, kept);
    if (use_cm) advance_cm(cm, beam);
  }

  // A prefix with a trailing space ends as the same transcript as the one without: keep the
  // better of the two.
  std::vector<std::pair<std::string, double>> final_;
  std::unordered_map<std::string, size_t> where;
  for (const Entry& e : beam.entries) {
    double score = logadd(e.p_b, e.p_nb) + e.pre->lm + finish(*e.pre, cfg, wlm);
    std::string text = e.pre->text;
    text.erase(text.find_last_not_of(SPACE) + 1);
    auto it = where.find(text);
    double best = it == where.end() ? NEG_INF : final_[it->second].second;
    if (score > best) {
      if (it == where.end()) {
        where.emplace(text, final_.size());
        final_.emplace_back(text, score);
      } else {
        final_[it->second].second = score;
      }
    }
  }
  std::stable_sort(final_.begin(), final_.end(),
                   [](const auto& a, const auto& b) { return a.second > b.second; });
  return final_;
}

}  // namespace

PYBIND11_MODULE(beam_cpp, m) {
  m.doc() = "C++ port of shared.decode.beam.beam_search and the KenLM adapter in wlm.py.";
  // Its copy of the vocab, for the test that holds it to shared/vocab.py.
  m.attr("CHARS") = std::string(CHARS);
  m.attr("BLANK_IDX") = BLANK_IDX;
  m.attr("EOS_IDX") = EOS_IDX;
  m.attr("FIRST_CHAR") = FIRST_CHAR;
  m.attr("LAST_CHAR") = LAST_CHAR;
  py::class_<WordLM>(m, "WordLM")
      .def(py::init<const std::string&>(), py::arg("arpa"));
  m.def("beam_search", &beam_search, py::arg("logp"), py::arg("cfg"),
        py::arg("cm") = py::none(), py::arg("wlm") = py::none());
}
