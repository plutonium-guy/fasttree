// Shared shim pieces: the C entry points, the last-error string, argument
// checks, parameter splitting and dispatch to the engine halves.
#include "ft_api.h"

#include <xgboost/c_api.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "ft_internal.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef FT_LIGHTGBM_VERSION
#error "FT_LIGHTGBM_VERSION must be defined by the build (read from LightGBM's VERSION.txt)"
#endif

struct FtDataset {
  ft::DatasetPtr impl;
};

struct FtBooster {
  int engine;
  std::unique_ptr<ft::Booster> impl;
};

namespace {

thread_local std::string g_last_error;
int g_threads = 1;
int g_max_bin = 0;

void SetError(std::string msg) { g_last_error = std::move(msg); }

// Runs body, turning any exception into -1 plus the last-error message.
template <typename F>
int Guard(F&& body) {
  try {
    body();
    return 0;
  } catch (const std::exception& e) {
    SetError(e.what()[0] ? e.what() : "unknown error");
  } catch (...) {
    SetError("unknown error");
  }
  return -1;
}

void Require(bool cond, const char* msg) {
  if (!cond) throw ft::Error(msg);
}

void RequireEngine(int engine) {
  if (engine != FT_XGBOOST && engine != FT_LIGHTGBM) {
    throw ft::Error("unknown engine " + std::to_string(engine));
  }
}

bool HasSpace(const std::string& s) {
  return std::any_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
}

std::string Trim(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

// "key=value" lines separated by '\n'; blank lines are ignored. Keys and values
// may not contain whitespace (LightGBM's own parameter string is space-separated).
ft::Params ParseParams(const char* text) {
  ft::Params out;
  if (!text) return out;
  const std::string all(text);
  size_t start = 0;
  while (start <= all.size()) {
    size_t end = all.find('\n', start);
    if (end == std::string::npos) end = all.size();
    const std::string line = Trim(all.substr(start, end - start));
    start = end + 1;
    if (line.empty()) continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos || eq == 0) {
      throw ft::Error("bad parameter line \"" + line + "\": expected key=value");
    }
    std::string key = Trim(line.substr(0, eq));
    std::string value = Trim(line.substr(eq + 1));
    if (key.empty() || HasSpace(key) || HasSpace(value)) {
      throw ft::Error("bad parameter line \"" + line + "\": key and value may not contain spaces");
    }
    out.emplace_back(std::move(key), std::move(value));
  }
  return out;
}

const char* XGBoostVersionString() {
  static const std::string version = [] {
    int major = 0, minor = 0, patch = 0;
    XGBoostVersion(&major, &minor, &patch);
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
  }();
  return version.c_str();
}

// Checks the arguments shared by both dataset calls and builds the dataset.
int CreateDataset(int engine, ft::DatasetSpec spec, const int* cat_idx, int n_cat, const FtDataset* reference,
                  FtDataset** out) {
  if (out) *out = nullptr;
  return Guard([&] {
    RequireEngine(engine);
    Require(out != nullptr, "out is NULL");
    Require(spec.data != nullptr, "data is NULL");
    Require(spec.rows > 0 && spec.cols > 0, "rows and cols must be positive");
    // Sizes are computed in 32 bits on wasm32; keep rows*cols addressable.
    Require(static_cast<long long>(spec.rows) * spec.cols <= INT32_MAX, "rows * cols exceeds 2^31-1 values");
    Require(n_cat >= 0, "n_cat must not be negative");
    Require(n_cat == 0 || cat_idx != nullptr, "cat_idx is NULL but n_cat > 0");

    const int rows = spec.rows;
    const int cols = spec.cols;
    spec.cat_idx.assign(cat_idx, cat_idx + n_cat);
    std::sort(spec.cat_idx.begin(), spec.cat_idx.end());
    for (int c : spec.cat_idx) {
      if (c < 0 || c >= cols) throw ft::Error("categorical column " + std::to_string(c) + " out of range");
    }
    Require(std::adjacent_find(spec.cat_idx.begin(), spec.cat_idx.end()) == spec.cat_idx.end(),
            "categorical column listed twice");
    if (reference) {
      spec.reference = reference->impl;
      Require(spec.reference->engine == engine, "reference dataset belongs to the other engine");
      Require(spec.reference->cols == cols, "reference dataset has a different number of columns");
      Require(spec.reference->cat_idx == spec.cat_idx,
              "categorical columns differ from the reference dataset's");
    }
    if (!spec.labels) spec.keep_raw = true;

    std::shared_ptr<ft::Dataset> ds =
        engine == FT_XGBOOST ? ft::XgbCreateDataset(spec) : ft::LgbCreateDataset(spec);
    ds->engine = engine;
    ds->rows = rows;
    ds->cols = cols;
    ds->has_labels = spec.labels != nullptr;
    ds->cat_idx = spec.cat_idx;
    *out = new FtDataset{std::move(ds)};
  });
}

}  // namespace

int ft::Threads() { return g_threads; }
int ft::MaxBin() { return g_max_bin; }

extern "C" {

const char* ft_last_error(void) { return g_last_error.c_str(); }

const char* ft_engine_version(int engine) {
  switch (engine) {
    case FT_XGBOOST:
      return XGBoostVersionString();
    case FT_LIGHTGBM:
      // LightGBM's C API has no version call and no version header; the build
      // passes the contents of the submodule's VERSION.txt.
      return FT_LIGHTGBM_VERSION;
    default:
      SetError("unknown engine " + std::to_string(engine));
      return nullptr;
  }
}

void ft_set_max_bin(int max_bin) { g_max_bin = max_bin > 1 ? max_bin : 0; }

int ft_set_threads(int threads) {
#ifdef _OPENMP
  if (threads < 1) threads = 1;
  omp_set_num_threads(threads);
  g_threads = omp_get_max_threads();
#else
  (void)threads;
  g_threads = 1;
#endif
  return g_threads;
}

int ft_dataset_create(int engine, const float* data, int rows, int cols, const float* labels,
                      const int* cat_idx, int n_cat, const FtDataset* reference, FtDataset** out) {
  return CreateDataset(engine, ft::DatasetSpec{data, rows, cols, labels, {}, nullptr}, cat_idx, n_cat, reference,
                       out);
}

int ft_dataset_create_rows(int engine, const float* data, int data_rows, int cols, const int* row_idx, int rows,
                           const float* labels, const int* cat_idx, int n_cat, const FtDataset* reference,
                           int keep_raw, FtDataset** out) {
  if (out) *out = nullptr;
  std::vector<float> picked;
  const int rc = Guard([&] {
    Require(data != nullptr, "data is NULL");
    Require(row_idx != nullptr, "row_idx is NULL");
    Require(rows > 0 && cols > 0 && data_rows > 0, "rows and cols must be positive");
    Require(static_cast<long long>(data_rows) * cols <= INT32_MAX, "rows * cols exceeds 2^31-1 values");
    Require(static_cast<long long>(rows) * cols <= INT32_MAX, "rows * cols exceeds 2^31-1 values");
    picked.resize(static_cast<size_t>(rows) * cols);
    for (int i = 0; i < rows; ++i) {
      const int r = row_idx[i];
      if (r < 0 || r >= data_rows) throw ft::Error("row " + std::to_string(r) + " out of range");
      std::copy_n(data + static_cast<size_t>(r) * cols, cols, picked.data() + static_cast<size_t>(i) * cols);
    }
  });
  if (rc != 0) return rc;
  ft::DatasetSpec spec{picked.data(), rows, cols, labels, {}, nullptr};
  spec.owned = &picked;
  spec.keep_raw = keep_raw != 0;
  return CreateDataset(engine, std::move(spec), cat_idx, n_cat, reference, out);
}

int ft_dataset_set_weights(FtDataset* ds, const float* weights, int rows) {
  return Guard([&] {
    Require(ds != nullptr, "dataset is NULL");
    Require(weights != nullptr, "weights is NULL");
    Require(ds->impl->has_labels, "weights need a dataset with labels");
    Require(rows == ds->impl->rows, "one weight per row is needed");
    for (int i = 0; i < rows; ++i) {
      if (!(weights[i] > 0.0f) || !std::isfinite(weights[i])) throw ft::Error("weights must be positive numbers");
    }
    ds->impl->SetWeights(weights, rows);
  });
}

void ft_dataset_free(FtDataset* ds) { delete ds; }

int ft_booster_create(int engine, const FtDataset* train, const char* params, FtBooster** out) {
  if (out) *out = nullptr;
  return Guard([&] {
    RequireEngine(engine);
    Require(out != nullptr, "out is NULL");
    Require(train != nullptr, "train dataset is NULL");
    Require(train->impl->engine == engine, "train dataset belongs to the other engine");
    Require(train->impl->has_labels, "train dataset has no labels (it was created predict-only)");
    const ft::Params p = ParseParams(params);
    auto impl = engine == FT_XGBOOST ? ft::XgbCreateBooster(train->impl, p)
                                     : ft::LgbCreateBooster(train->impl, p);
    *out = new FtBooster{engine, std::move(impl)};
  });
}

int ft_booster_set_valid(FtBooster* b, const FtDataset* valid) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(valid != nullptr, "valid dataset is NULL");
    Require(valid->impl->engine == b->engine, "valid dataset belongs to the other engine");
    Require(valid->impl->has_labels, "valid dataset has no labels (it was created predict-only)");
    b->impl->SetValid(valid->impl);
  });
}

int ft_booster_update(FtBooster* b) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    b->impl->Update();
  });
}

int ft_booster_eval(FtBooster* b, double* out) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(out != nullptr, "out is NULL");
    *out = b->impl->Eval();
  });
}

int ft_booster_num_outputs(const FtBooster* b, int* out) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(out != nullptr, "out is NULL");
    *out = b->impl->NumOutputs();
  });
}

int ft_booster_predict(FtBooster* b, const FtDataset* data, int num_iteration, double* out,
                       int out_len) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(data != nullptr, "dataset is NULL");
    Require(out != nullptr, "out is NULL");
    Require(data->impl->engine == b->engine, "dataset belongs to the other engine");
    Require(num_iteration >= 0, "num_iteration must not be negative (0 = all rounds)");
    const long long need = static_cast<long long>(data->impl->rows) * b->impl->NumOutputs();
    if (out_len != need) {
      throw ft::Error("out_len is " + std::to_string(out_len) + ", expected rows * num_outputs = " +
                      std::to_string(need));
    }
    b->impl->Predict(*data->impl, num_iteration, out, out_len);
  });
}

int ft_booster_contrib(FtBooster* b, const FtDataset* data, int num_iteration, double* out,
                       int out_len) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(data != nullptr, "dataset is NULL");
    Require(out != nullptr, "out is NULL");
    Require(data->impl->engine == b->engine, "dataset belongs to the other engine");
    Require(num_iteration >= 0, "num_iteration must not be negative (0 = all rounds)");
    const long long need = static_cast<long long>(data->impl->rows) * b->impl->NumOutputs() *
                           (data->impl->cols + 1);
    if (out_len != need) {
      throw ft::Error("out_len is " + std::to_string(out_len) +
                      ", expected rows * num_outputs * (cols + 1) = " + std::to_string(need));
    }
    b->impl->Contrib(*data->impl, num_iteration, out, out_len);
  });
}

int ft_booster_importance_gain(FtBooster* b, double* out, int cols) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(out != nullptr, "out is NULL");
    Require(cols > 0, "cols must be positive");
    b->impl->ImportanceGain(out, cols);
  });
}

int ft_booster_save(FtBooster* b, const char** out, int* out_len) {
  return Guard([&] {
    Require(b != nullptr, "booster is NULL");
    Require(out != nullptr && out_len != nullptr, "out is NULL");
    const std::string& text = b->impl->Save();
    Require(text.size() <= 0x7fffffff, "model is larger than 2 GB");
    *out = text.c_str();
    *out_len = static_cast<int>(text.size());
  });
}

int ft_booster_load(int engine, const char* buf, int len, FtBooster** out) {
  if (out) *out = nullptr;
  return Guard([&] {
    RequireEngine(engine);
    Require(out != nullptr, "out is NULL");
    Require(buf != nullptr && len > 0, "model buffer is empty");
    auto impl = engine == FT_XGBOOST ? ft::XgbLoadBooster(buf, len) : ft::LgbLoadBooster(buf, len);
    *out = new FtBooster{engine, std::move(impl)};
  });
}

void ft_booster_free(FtBooster* b) { delete b; }

}  // extern "C"
