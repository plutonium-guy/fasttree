// LightGBM half of the shim: each operation maps onto LightGBM's C API.
#include <LightGBM/c_api.h>

#include <string>
#include <vector>

#include "ft_internal.h"

namespace ft {
namespace {

void Check(int rc) {
  if (rc != 0) throw Error(LGBM_GetLastError());
}

// Settings LightGBM reads only when a Dataset is constructed, so they cannot
// come from the booster parameter string: the global-constraint
// feature_pre_filter=false, plus silent construction on the threads in use.
std::string DatasetParams() {
  return "feature_pre_filter=false verbosity=-1 num_threads=" + std::to_string(Threads());
}

std::string PredictParams() { return "num_threads=" + std::to_string(Threads()); }

struct LgbDataset : Dataset {
  DatasetHandle handle = nullptr;  // nullptr for a predict-only dataset
  std::vector<float> matrix;       // row-major copy for LGBM_BoosterPredictForMat
  bool raw = true;                 // false: training only, the matrix was let go once binned
  ~LgbDataset() override {
    if (handle) LGBM_DatasetFree(handle);
  }
  void SetWeights(const float* weights, int n) const override {
    Check(LGBM_DatasetSetField(handle, "weight", weights, n, C_API_DTYPE_FLOAT32));
  }
};

const LgbDataset& AsLgb(const Dataset& ds) { return static_cast<const LgbDataset&>(ds); }

class LgbBooster : public Booster {
 public:
  // train is nullptr for a loaded booster.
  LgbBooster(BoosterHandle handle, DatasetPtr train) : handle_(handle), train_(std::move(train)) {
    Check(LGBM_BoosterGetNumClasses(handle_, &num_outputs_));
  }
  ~LgbBooster() override { LGBM_BoosterFree(handle_); }

  void SetValid(DatasetPtr valid) override {
    RequireTrainable();
    if (valid_) throw Error("validation set already set");
    Check(LGBM_BoosterAddValidData(handle_, AsLgb(*valid).handle));
    valid_ = std::move(valid);
  }

  void Update() override {
    RequireTrainable();
    int finished = 0;  // 1 when no further split is possible; the round is then a no-op
    Check(LGBM_BoosterUpdateOneIter(handle_, &finished));
  }

  double Eval() override {
    RequireTrainable();
    if (!valid_) throw Error("no validation set: call ft_booster_set_valid first");
    int count = 0;
    Check(LGBM_BoosterGetEvalCounts(handle_, &count));
    if (count <= 0) throw Error("no eval metric configured");
    std::vector<double> results(count);
    int len = 0;
    Check(LGBM_BoosterGetEval(handle_, 1, &len, results.data()));  // data_idx 1 = first valid set
    if (len <= 0) throw Error("LightGBM returned no eval result");
    return results[0];
  }

  int NumOutputs() const override { return num_outputs_; }

  void Predict(const Dataset& data, int num_iteration, double* out, int out_len) override {
    const LgbDataset& ds = Raw(data);
    int64_t len = 0;
    Check(LGBM_BoosterPredictForMat(handle_, ds.matrix.data(), C_API_DTYPE_FLOAT32, ds.rows, ds.cols, 1,
                                    C_API_PREDICT_NORMAL, 0, num_iteration > 0 ? num_iteration : -1,
                                    PredictParams().c_str(), &len, out));
    if (len != out_len) {
      throw Error("LightGBM returned " + std::to_string(len) + " predictions, expected " +
                  std::to_string(out_len));
    }
  }

  void Contrib(const Dataset& data, int num_iteration, double* out, int out_len) override {
    const LgbDataset& ds = Raw(data);
    int64_t len = 0;
    Check(LGBM_BoosterPredictForMat(handle_, ds.matrix.data(), C_API_DTYPE_FLOAT32, ds.rows, ds.cols, 1,
                                    C_API_PREDICT_CONTRIB, 0, num_iteration > 0 ? num_iteration : -1,
                                    PredictParams().c_str(), &len, out));
    if (len != out_len) {
      throw Error("LightGBM returned " + std::to_string(len) + " contributions, expected " +
                  std::to_string(out_len));
    }
  }

  void ImportanceGain(double* out, int cols) override {
    int num_feature = 0;
    Check(LGBM_BoosterGetNumFeature(handle_, &num_feature));
    if (num_feature != cols) {
      throw Error("cols is " + std::to_string(cols) + ", the model has " + std::to_string(num_feature) +
                  " features");
    }
    Check(LGBM_BoosterFeatureImportance(handle_, 0, C_API_FEATURE_IMPORTANCE_GAIN, out));
  }

  const std::string& Save() override {
    int64_t need = 0;
    Check(LGBM_BoosterSaveModelToString(handle_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &need, nullptr));
    std::vector<char> buf(need);
    Check(LGBM_BoosterSaveModelToString(handle_, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, need, &need,
                                        buf.data()));
    saved_.assign(buf.data(), need > 0 ? need - 1 : 0);  // need counts the trailing '\0'
    return saved_;
  }

 private:
  void RequireTrainable() const {
    if (!train_) throw Error("a loaded booster has no training data; it can only predict and save");
  }

  static const LgbDataset& Raw(const Dataset& data) {
    const LgbDataset& ds = AsLgb(data);
    if (!ds.raw) throw Error("this dataset was made for training only and cannot be predicted");
    return ds;
  }

  BoosterHandle handle_;
  DatasetPtr train_;
  DatasetPtr valid_;
  int num_outputs_ = 1;
  std::string saved_;
};

}  // namespace

std::shared_ptr<Dataset> LgbCreateDataset(const DatasetSpec& spec) {
  auto ds = std::make_shared<LgbDataset>();
  if (spec.owned) {
    ds->matrix.swap(*spec.owned);
  } else {
    ds->matrix.assign(spec.data, spec.data + static_cast<size_t>(spec.rows) * spec.cols);
  }
  // A predict-only dataset is only ever passed to LGBM_BoosterPredictForMat,
  // which takes the raw matrix; no LightGBM Dataset (binning) is needed.
  if (!spec.labels) return ds;

  DatasetHandle reference = nullptr;
  if (spec.reference) {
    reference = AsLgb(*spec.reference).handle;
    if (!reference) throw Error("reference dataset is predict-only; pass the training dataset");
  }
  std::string params = DatasetParams();
  if (MaxBin() > 0 && !spec.reference) params += " max_bin=" + std::to_string(MaxBin());
  if (!spec.cat_idx.empty()) {
    params += " categorical_feature=";
    for (size_t i = 0; i < spec.cat_idx.size(); ++i) {
      if (i) params += ',';
      params += std::to_string(spec.cat_idx[i]);
    }
  }
  Check(LGBM_DatasetCreateFromMat(ds->matrix.data(), C_API_DTYPE_FLOAT32, spec.rows, spec.cols, 1,
                                  params.c_str(), reference, &ds->handle));
  Check(LGBM_DatasetSetField(ds->handle, "label", spec.labels, spec.rows, C_API_DTYPE_FLOAT32));
  if (!spec.keep_raw) {
    // The bins are all training needs; the raw copy would only cost memory.
    std::vector<float>().swap(ds->matrix);
    ds->raw = false;
  }
  return ds;
}

std::unique_ptr<Booster> LgbCreateBooster(DatasetPtr train, const Params& params) {
  std::string joined;
  for (const auto& [k, v] : params) {
    if (!joined.empty()) joined += ' ';
    joined += k + "=" + v;
  }
  BoosterHandle h = nullptr;
  Check(LGBM_BoosterCreate(AsLgb(*train).handle, joined.c_str(), &h));
  try {
    return std::make_unique<LgbBooster>(h, std::move(train));
  } catch (...) {
    LGBM_BoosterFree(h);
    throw;
  }
}

std::unique_ptr<Booster> LgbLoadBooster(const char* buf, int len) {
  const std::string text(buf, len);  // LightGBM needs a NUL-terminated string
  int iterations = 0;
  BoosterHandle h = nullptr;
  Check(LGBM_BoosterLoadModelFromString(text.c_str(), &iterations, &h));
  try {
    return std::make_unique<LgbBooster>(h, nullptr);
  } catch (...) {
    LGBM_BoosterFree(h);
    throw;
  }
}

}  // namespace ft
