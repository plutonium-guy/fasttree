// Trains fixed cases through ft_api.h and prints one JSON line per case.
// Built natively and as a Node-runnable WASM program from this same source;
// engine/test/compare.mjs checks that both builds agree.
//   engine/build-native/ft_parity > n.jsonl
//   node engine/build-wasm/ft_parity.js > w.jsonl
// Shim behaviours that must hold on both builds (error paths, dataset lifetime,
// num_iteration, predict-only datasets) are asserted here; a failed assertion
// prints to stderr and exits 1.
#include "ft_api.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 5000;
constexpr int kCols = 10;
constexpr int kTrainRows = 4000;  // 80/20 split by row index
constexpr int kRounds = 50;
constexpr int kPrintedPreds = 300;
constexpr int kNanCol = 3;
constexpr int kCatCol = 5;
constexpr int kCatLevels = 12;

uint64_t rng_state = 88172645463325252ULL;
double Rnd() {  // xorshift64, identical on every platform
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (rng_state >> 11) * (1.0 / 9007199254740992.0);
}

[[noreturn]] void Fail(const std::string& what) {
  std::fprintf(stderr, "parity: %s\n", what.c_str());
  std::exit(1);
}

#define OK(call)                                                                    \
  do {                                                                              \
    if ((call) != 0) Fail(std::string(#call) + " failed: " + ft_last_error());      \
  } while (0)

// The call must fail cleanly with a non-empty message.
#define EXPECT_ERR(call)                                                            \
  do {                                                                              \
    if ((call) != -1) Fail(std::string(#call) + " should have returned -1");        \
    if (ft_last_error()[0] == '\0') Fail(std::string(#call) + " left no message");  \
  } while (0)

#define EXPECT(cond)                                     \
  do {                                                   \
    if (!(cond)) Fail(std::string("expected ") + #cond); \
  } while (0)

std::string JsonString(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", c);
      out += buf;
    } else {
      out += static_cast<char>(c);
    }
  }
  return out + "\"";
}

std::string JsonNumber(double v, const char* fmt) {
  if (!std::isfinite(v)) return "null";
  char buf[40];
  std::snprintf(buf, sizeof buf, fmt, v);
  return buf;
}

std::string JsonArray(const double* v, int n) {
  std::string out = "[";
  for (int i = 0; i < n; ++i) {
    if (i) out += ',';
    out += JsonNumber(v[i], "%.9g");
  }
  return out + "]";
}

std::string Fnv1aHex(const char* buf, int len) {
  uint64_t h = 1469598103934665603ULL;
  for (int i = 0; i < len; ++i) h = (h ^ static_cast<unsigned char>(buf[i])) * 1099511628211ULL;
  char out[17];
  std::snprintf(out, sizeof out, "%016llx", static_cast<unsigned long long>(h));
  return out;
}

enum Task { kRegression, kBinary, kMulticlass3 };
const char* const kTaskNames[] = {"regression", "binary", "multiclass3"};
const int kTaskOutputs[] = {1, 1, 3};

struct Data {
  std::vector<float> x_num, x_cat;      // row-major kRows x kCols
  std::vector<double> s_num, s_cat;     // latent signal per row
};

Data MakeData() {
  Data d;
  d.x_num.resize(static_cast<size_t>(kRows) * kCols);
  d.s_num.resize(kRows);
  d.s_cat.resize(kRows);
  std::vector<float> codes(kRows);
  for (int i = 0; i < kRows; ++i) {
    float* r = &d.x_num[static_cast<size_t>(i) * kCols];
    for (int j = 0; j < kCols; ++j) r[j] = static_cast<float>(Rnd() * 10 - 5);
    const bool missing = Rnd() < 0.05;
    const int cat = static_cast<int>(Rnd() * kCatLevels);
    const double noise = Rnd();
    const double r3 = missing ? 0.0 : r[kNanCol];
    const double base = r[0] * r[1] + (r[2] > 1 ? 3 : -2) + 0.5 * r[4] * r[4] + 0.2 * r3 + noise;
    d.s_num[i] = base + 0.3 * r[kCatCol];
    d.s_cat[i] = base + (cat % 3 == 0 ? 2.0 : -1.0);
    if (missing) r[kNanCol] = NAN;
    codes[i] = static_cast<float>(cat);
  }
  // Categorical variant: column 5 replaced by the 12-level code.
  d.x_cat = d.x_num;
  for (int i = 0; i < kRows; ++i) d.x_cat[static_cast<size_t>(i) * kCols + kCatCol] = codes[i];
  return d;
}

std::vector<float> Labels(Task task, const std::vector<double>& s) {
  std::vector<float> y(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    switch (task) {
      case kRegression: y[i] = static_cast<float>(s[i]); break;
      case kBinary: y[i] = s[i] > 4.0 ? 1.0f : 0.0f; break;
      case kMulticlass3: y[i] = s[i] < 1.0 ? 0.0f : (s[i] < 7.0 ? 1.0f : 2.0f); break;
    }
  }
  return y;
}

std::string Params(int engine, Task task) {
  if (engine == FT_XGBOOST) {
    std::string p = "nthread=1\ntree_method=hist\nverbosity=0\nseed=42\nsubsample=0.8\n";
    switch (task) {
      case kRegression: return p + "objective=reg:squarederror\neval_metric=rmse";
      case kBinary: return p + "objective=binary:logistic\neval_metric=logloss";
      case kMulticlass3: return p + "objective=multi:softprob\neval_metric=mlogloss\nnum_class=3";
    }
  } else {
    std::string p =
        "num_threads=1\ndeterministic=true\nforce_row_wise=true\nverbosity=-1\n"
        "feature_pre_filter=false\nseed=42\nbagging_fraction=0.8\nbagging_freq=1\n";
    switch (task) {
      case kRegression: return p + "objective=regression\nmetric=rmse";
      case kBinary: return p + "objective=binary\nmetric=binary_logloss";
      case kMulticlass3: return p + "objective=multiclass\nmetric=multi_logloss\nnum_class=3";
    }
  }
  return "";
}

const char* EngineName(int engine) { return engine == FT_XGBOOST ? "xgboost" : "lightgbm"; }

double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
  EXPECT(a.size() == b.size());
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
  return m;
}

std::vector<double> Predict(FtBooster* b, const FtDataset* ds, int rows, int outputs, int num_iteration) {
  std::vector<double> out(static_cast<size_t>(rows) * outputs);
  OK(ft_booster_predict(b, ds, num_iteration, out.data(), static_cast<int>(out.size())));
  return out;
}

void RunCase(const Data& d, Task task, bool categorical, int engine) {
  const std::vector<float>& x = categorical ? d.x_cat : d.x_num;
  const std::vector<float> y = Labels(task, categorical ? d.s_cat : d.s_num);
  const int valid_rows = kRows - kTrainRows;
  const float* x_valid = x.data() + static_cast<size_t>(kTrainRows) * kCols;
  const int cat_idx[] = {kCatCol};
  const int n_cat = categorical ? 1 : 0;

  FtDataset *train = nullptr, *valid = nullptr, *test = nullptr;
  OK(ft_dataset_create(engine, x.data(), kTrainRows, kCols, y.data(), cat_idx, n_cat, nullptr, &train));
  OK(ft_dataset_create(engine, x_valid, valid_rows, kCols, y.data() + kTrainRows, cat_idx, n_cat, train,
                       &valid));
  // Predict-only copy of the validation rows.
  OK(ft_dataset_create(engine, x_valid, valid_rows, kCols, nullptr, cat_idx, n_cat, train, &test));

  const std::string params = Params(engine, task);
  FtBooster* scratch = nullptr;
  EXPECT_ERR(ft_booster_create(engine, test, params.c_str(), &scratch));  // no labels
  EXPECT(scratch == nullptr);

  FtBooster* b = nullptr;
  OK(ft_booster_create(engine, train, params.c_str(), &b));
  double metric = 0;
  EXPECT_ERR(ft_booster_eval(b, &metric));  // no validation set yet
  OK(ft_booster_set_valid(b, valid));
  for (int i = 0; i < kRounds; ++i) OK(ft_booster_update(b));
  OK(ft_booster_eval(b, &metric));

  int outputs = 0;
  OK(ft_booster_num_outputs(b, &outputs));
  EXPECT(outputs == kTaskOutputs[task]);

  std::vector<double> preds = Predict(b, test, valid_rows, outputs, 0);
  EXPECT(MaxAbsDiff(preds, Predict(b, valid, valid_rows, outputs, 0)) == 0);
  EXPECT(MaxAbsDiff(preds, Predict(b, test, valid_rows, outputs, kRounds)) == 0);
  EXPECT(MaxAbsDiff(preds, Predict(b, test, valid_rows, outputs, 10)) > 0);
  EXPECT_ERR(ft_booster_predict(b, test, 0, preds.data(), static_cast<int>(preds.size()) - 1));

  std::vector<double> importance(kCols);
  OK(ft_booster_importance_gain(b, importance.data(), kCols));

  const char* model = nullptr;
  int model_len = 0;
  OK(ft_booster_save(b, &model, &model_len));
  const std::string model_copy(model, model_len);

  FtBooster* reloaded = nullptr;
  OK(ft_booster_load(engine, model_copy.data(), model_len, &reloaded));
  int reloaded_outputs = 0;
  OK(ft_booster_num_outputs(reloaded, &reloaded_outputs));
  EXPECT(reloaded_outputs == outputs);
  const double reload_diff = MaxAbsDiff(preds, Predict(reloaded, test, valid_rows, outputs, 0));
  EXPECT_ERR(ft_booster_update(reloaded));  // a loaded booster has no training data
  ft_booster_free(reloaded);

  // The booster keeps its training data alive after the caller frees the handle.
  ft_dataset_free(train);
  ft_dataset_free(valid);
  OK(ft_booster_update(b));
  double metric_after_free = 0;
  OK(ft_booster_eval(b, &metric_after_free));
  EXPECT(std::isfinite(metric_after_free));
  ft_booster_free(b);
  ft_dataset_free(test);

  std::string name = kTaskNames[task];
  if (categorical) name += "_cat";
  std::printf("{\"case\":%s,\"engine\":\"%s\",\"metric\":%s,\"model_fnv1a\":\"%s\",\"num_outputs\":%d,"
              "\"preds\":%s,\"importance\":%s,\"reload_max_abs_diff\":%s}\n",
              JsonString(name).c_str(), EngineName(engine), JsonNumber(metric, "%.17g").c_str(),
              Fnv1aHex(model_copy.data(), model_len).c_str(), outputs,
              JsonArray(preds.data(), kPrintedPreds).c_str(), JsonArray(importance.data(), kCols).c_str(),
              JsonNumber(reload_diff, "%.17g").c_str());
}

void ErrorCase(const Data& d, int engine) {
  const std::vector<float> y = Labels(kRegression, d.s_num);
  FtDataset* train = nullptr;
  OK(ft_dataset_create(engine, d.x_num.data(), kTrainRows, kCols, y.data(), nullptr, 0, nullptr, &train));
  FtBooster* b = nullptr;
  EXPECT_ERR(ft_booster_create(engine, train, "objective=not_a_real_objective", &b));
  EXPECT(b == nullptr);
  const std::string msg = ft_last_error();

  // Other bad input must fail cleanly too, without trapping.
  EXPECT_ERR(ft_booster_create(engine, train, "no_equals_sign", &b));
  EXPECT_ERR(ft_booster_create(1 - engine, train, "", &b));  // dataset of the other engine
  EXPECT_ERR(ft_booster_load(engine, "not a model", 11, &b));
  EXPECT(b == nullptr);
  const int bad_cat[] = {kCols};
  FtDataset* ds = nullptr;
  EXPECT_ERR(ft_dataset_create(engine, d.x_num.data(), kTrainRows, kCols, y.data(), bad_cat, 1, nullptr, &ds));
  EXPECT(ds == nullptr);
  // rows * cols beyond 32-bit range is rejected before any data is read.
  EXPECT_ERR(ft_dataset_create(engine, d.x_num.data(), 1 << 30, 4, nullptr, nullptr, 0, nullptr, &ds));
  EXPECT(ds == nullptr);
  ft_dataset_free(train);
  std::printf("{\"case\":\"error\",\"engine\":\"%s\",\"msg\":%s}\n", EngineName(engine),
              JsonString(msg).c_str());
}

}  // namespace

int main() {
  const Data d = MakeData();
  for (bool categorical : {false, true}) {
    for (Task task : {kRegression, kBinary, kMulticlass3}) {
      for (int engine : {FT_XGBOOST, FT_LIGHTGBM}) RunCase(d, task, categorical, engine);
    }
  }
  for (int engine : {FT_XGBOOST, FT_LIGHTGBM}) ErrorCase(d, engine);
  std::fflush(stdout);
  return 0;
}
