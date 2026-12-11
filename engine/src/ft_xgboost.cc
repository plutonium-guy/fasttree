// XGBoost half of the shim: each operation maps onto XGBoost's C API.
#include <xgboost/c_api.h>

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "ft_internal.h"

namespace ft {
namespace {

void Check(int rc) {
  if (rc != 0) throw Error(XGBGetLastError());
}

struct XgbDataset : Dataset {
  DMatrixHandle handle = nullptr;
  ~XgbDataset() override {
    if (handle) XGDMatrixFree(handle);
  }
  void SetWeights(const float* weights, int n) const override {
    Check(XGDMatrixSetFloatInfo(handle, "weight", weights, n));
  }
};

DMatrixHandle Handle(const Dataset& ds) { return static_cast<const XgbDataset&>(ds).handle; }

// Value of "key":"value" (XGBoost writes config values as strings), searched from `from`.
std::string ConfigValue(const std::string& json, const std::string& key, size_t from = 0) {
  const std::string pat = "\"" + key + "\":\"";
  const size_t p = json.find(pat, from);
  if (p == std::string::npos) return "";
  const size_t b = p + pat.size();
  const size_t e = json.find('"', b);
  return e == std::string::npos ? "" : json.substr(b, e - b);
}

class XgbBooster : public Booster {
 public:
  // train is nullptr for a loaded booster.
  XgbBooster(BoosterHandle handle, DatasetPtr train) : handle_(handle), train_(std::move(train)) {}
  ~XgbBooster() override { XGBoosterFree(handle_); }

  // Reads the output count from the learner configuration. Configuring also
  // validates the parameters, so a bad objective fails at creation.
  void Configure() {
    bst_ulong len = 0;
    const char* cfg = nullptr;
    Check(XGBoosterSaveJsonConfig(handle_, &len, &cfg));
    const std::string json(cfg, len);
    const int num_class = std::atoi(ConfigValue(json, "num_class").c_str());
    const size_t obj = json.find("\"objective\":{");
    const std::string objective = obj == std::string::npos ? "" : ConfigValue(json, "name", obj);
    // multi:softmax predicts one class label per row; multi:softprob one probability per class.
    num_outputs_ = (num_class > 1 && objective != "multi:softmax") ? num_class : 1;
  }

  void SetValid(DatasetPtr valid) override {
    RequireTrainable();
    if (valid_) throw Error("validation set already set");
    valid_ = std::move(valid);
  }

  void Update() override {
    RequireTrainable();
    Check(XGBoosterUpdateOneIter(handle_, rounds_, Handle(*train_)));
    ++rounds_;
  }

  double Eval() override {
    RequireTrainable();
    if (!valid_) throw Error("no validation set: call ft_booster_set_valid first");
    DMatrixHandle mats[] = {Handle(*valid_)};
    const char* names[] = {"valid"};
    const char* result = nullptr;
    Check(XGBoosterEvalOneIter(handle_, rounds_ > 0 ? rounds_ - 1 : 0, mats, names, 1, &result));
    // "[iter]\tvalid-<metric>:<value>[\tvalid-<metric>:<value>...]": take the first metric.
    const std::string s(result);
    const size_t tab = s.find('\t');
    const size_t colon = tab == std::string::npos ? std::string::npos : s.find(':', tab);
    if (colon == std::string::npos) throw Error("no eval metric in \"" + s + "\"");
    const char* begin = s.c_str() + colon + 1;
    char* end = nullptr;
    const double v = std::strtod(begin, &end);
    if (end == begin || (*end != '\0' && *end != '\t')) throw Error("cannot parse eval result \"" + s + "\"");
    return v;
  }

  int NumOutputs() const override { return num_outputs_; }

  void Predict(const Dataset& data, int num_iteration, double* out, int out_len) override {
    const std::string config = R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":)" +
                               std::to_string(num_iteration) + R"(,"strict_shape":false})";
    const bst_ulong* shape = nullptr;
    bst_ulong dim = 0;
    const float* pred = nullptr;
    Check(XGBoosterPredictFromDMatrix(handle_, Handle(data), config.c_str(), &shape, &dim, &pred));
    bst_ulong n = 1;
    for (bst_ulong i = 0; i < dim; ++i) n *= shape[i];
    if (n != static_cast<bst_ulong>(out_len)) {
      throw Error("XGBoost returned " + std::to_string(n) + " predictions, expected " + std::to_string(out_len));
    }
    for (int i = 0; i < out_len; ++i) out[i] = pred[i];
  }

  void Contrib(const Dataset& data, int num_iteration, double* out, int out_len) override {
    // type 2 = feature contributions (TreeSHAP), one extra bias entry per output.
    const std::string config = R"({"type":2,"training":false,"iteration_begin":0,"iteration_end":)" +
                               std::to_string(num_iteration) + R"(,"strict_shape":false})";
    const bst_ulong* shape = nullptr;
    bst_ulong dim = 0;
    const float* pred = nullptr;
    Check(XGBoosterPredictFromDMatrix(handle_, Handle(data), config.c_str(), &shape, &dim, &pred));
    bst_ulong n = 1;
    for (bst_ulong i = 0; i < dim; ++i) n *= shape[i];
    if (n != static_cast<bst_ulong>(out_len)) {
      throw Error("XGBoost returned " + std::to_string(n) + " contributions, expected " + std::to_string(out_len));
    }
    for (int i = 0; i < out_len; ++i) out[i] = pred[i];
  }

  void ImportanceGain(double* out, int cols) override {
    bst_ulong num_feature = 0;
    Check(XGBoosterGetNumFeature(handle_, &num_feature));
    if (num_feature != static_cast<bst_ulong>(cols)) {
      throw Error("cols is " + std::to_string(cols) + ", the model has " + std::to_string(num_feature) +
                  " features");
    }
    bst_ulong n = 0, dim = 0;
    const char** names = nullptr;
    const bst_ulong* shape = nullptr;
    const float* scores = nullptr;
    Check(XGBoosterFeatureScore(handle_, R"({"importance_type":"total_gain"})", &n, &names, &dim, &shape, &scores));
    if (dim != 1) throw Error("total gain importance is only available for tree models");
    // Features never used in a split are absent. Names are XGBoost's defaults "f<column>".
    for (int i = 0; i < cols; ++i) out[i] = 0;
    for (bst_ulong i = 0; i < n; ++i) {
      const char* name = names[i];
      char* end = nullptr;
      const long col = name[0] == 'f' ? std::strtol(name + 1, &end, 10) : -1;
      if (!end || *end != '\0' || col < 0 || col >= cols) {
        throw Error(std::string("unexpected feature name \"") + name + "\" in importance");
      }
      out[col] = scores[i];
    }
  }

  const std::string& Save() override {
    bst_ulong len = 0;
    const char* buf = nullptr;
    Check(XGBoosterSaveModelToBuffer(handle_, R"({"format":"json"})", &len, &buf));
    saved_.assign(buf, len);
    return saved_;
  }

 private:
  void RequireTrainable() const {
    if (!train_) throw Error("a loaded booster has no training data; it can only predict and save");
  }

  BoosterHandle handle_;
  DatasetPtr train_;
  DatasetPtr valid_;
  int rounds_ = 0;
  int num_outputs_ = 1;
  std::string saved_;
};

}  // namespace

std::shared_ptr<Dataset> XgbCreateDataset(const DatasetSpec& spec) {
  // XGBoost builds hist bins from the booster's training data, so `reference` needs no handling.
  auto ds = std::make_shared<XgbDataset>();
  Check(XGDMatrixCreateFromMat(spec.data, spec.rows, spec.cols, NAN, &ds->handle));
  if (spec.labels) Check(XGDMatrixSetFloatInfo(ds->handle, "label", spec.labels, spec.rows));
  if (!spec.cat_idx.empty()) {
    std::vector<const char*> types(spec.cols, "q");
    for (int c : spec.cat_idx) types[c] = "c";
    Check(XGDMatrixSetStrFeatureInfo(ds->handle, "feature_type", types.data(), spec.cols));
  }
  return ds;
}

std::unique_ptr<Booster> XgbCreateBooster(DatasetPtr train, const Params& params) {
  DMatrixHandle mats[] = {Handle(*train)};
  BoosterHandle h = nullptr;
  Check(XGBoosterCreate(mats, 1, &h));
  auto b = std::make_unique<XgbBooster>(h, std::move(train));
  for (const auto& [k, v] : params) Check(XGBoosterSetParam(h, k.c_str(), v.c_str()));
  b->Configure();
  return b;
}

std::unique_ptr<Booster> XgbLoadBooster(const char* buf, int len) {
  BoosterHandle h = nullptr;
  Check(XGBoosterCreate(nullptr, 0, &h));
  auto b = std::make_unique<XgbBooster>(h, nullptr);
  Check(XGBoosterLoadModelFromBuffer(h, buf, len));
  b->Configure();
  return b;
}

}  // namespace ft
