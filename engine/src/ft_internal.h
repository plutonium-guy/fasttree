// Internal interface between the C entry points (ft_common.cc) and the two
// engine halves (ft_xgboost.cc, ft_lightgbm.cc). Engine code reports errors by
// throwing; ft_common.cc catches everything at the C boundary.
#ifndef FASTTREE_FT_INTERNAL_H_
#define FASTTREE_FT_INTERNAL_H_

#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ft {

// Thrown for shim-level errors; library errors are rethrown as this too.
struct Error : std::exception {
  explicit Error(std::string m) : msg(std::move(m)) {}
  const char* what() const noexcept override { return msg.c_str(); }
  std::string msg;
};

struct Dataset {
  virtual ~Dataset() = default;
  // One weight per row; only called on a dataset with labels.
  virtual void SetWeights(const float* weights, int rows) const = 0;
  int engine = 0;
  int rows = 0;
  int cols = 0;
  bool has_labels = false;
  std::vector<int> cat_idx;  // sorted
};
using DatasetPtr = std::shared_ptr<const Dataset>;

// Arguments for creating an engine dataset; already validated by ft_common.cc.
struct DatasetSpec {
  const float* data;
  int rows;
  int cols;
  const float* labels;           // nullptr = predict-only
  std::vector<int> cat_idx;      // sorted, unique, in range
  DatasetPtr reference;          // same engine, or nullptr
  // The rows of `data` in a buffer the engine may take over instead of copying (or nullptr).
  std::vector<float>* owned = nullptr;
  // false: a dataset with labels that is only trained on; the engine may drop its raw values
  // once they are binned, and predicting it is refused.
  bool keep_raw = true;
};

// Threads each library call may use (ft_set_threads); 1 in the single-threaded build.
int Threads();
// max_bin for LightGBM datasets made from now on (ft_set_max_bin); 0 = library default.
int MaxBin();

// "key=value" pairs in caller order.
using Params = std::vector<std::pair<std::string, std::string>>;

class Booster {
 public:
  virtual ~Booster() = default;
  virtual void SetValid(DatasetPtr valid) = 0;
  virtual void Update() = 0;
  virtual double Eval() = 0;
  virtual int NumOutputs() const = 0;
  // out_len has been checked against rows * NumOutputs().
  virtual void Predict(const Dataset& data, int num_iteration, double* out, int out_len) = 0;
  // out_len has been checked against rows * NumOutputs() * (cols + 1).
  virtual void Contrib(const Dataset& data, int num_iteration, double* out, int out_len) = 0;
  virtual void ImportanceGain(double* out, int cols) = 0;
  virtual const std::string& Save() = 0;
};

std::shared_ptr<Dataset> XgbCreateDataset(const DatasetSpec& spec);
std::unique_ptr<Booster> XgbCreateBooster(DatasetPtr train, const Params& params);
std::unique_ptr<Booster> XgbLoadBooster(const char* buf, int len);

std::shared_ptr<Dataset> LgbCreateDataset(const DatasetSpec& spec);
std::unique_ptr<Booster> LgbCreateBooster(DatasetPtr train, const Params& params);
std::unique_ptr<Booster> LgbLoadBooster(const char* buf, int len);

}  // namespace ft

#endif  // FASTTREE_FT_INTERNAL_H_
