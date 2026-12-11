// THROWAWAY SPIKE: train LightGBM through its C API on synthetic data,
// print timing, eval metric, predictions and a hash of the saved model.
#include <LightGBM/c_api.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define OK(call)                                                     \
  if ((call) != 0) {                                                 \
    std::fprintf(stderr, "LGBM error: %s\n", LGBM_GetLastError());   \
    return 1;                                                        \
  }

static uint64_t rng_state = 88172645463325252ULL;
static double rnd() {  // xorshift64, identical on every platform
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (rng_state >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char** argv) {
  const int rows = argc > 1 ? std::atoi(argv[1]) : 20000;
  const int cols = 20;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 100;
  const std::string extra = argc > 3 ? argv[3] : "bagging_fraction=0.8 bagging_freq=1";

  std::vector<float> x(static_cast<size_t>(rows) * cols), y(rows);
  for (int i = 0; i < rows; ++i) {
    float* r = &x[static_cast<size_t>(i) * cols];
    for (int j = 0; j < cols; ++j) r[j] = static_cast<float>(rnd() * 10 - 5);
    if (rnd() < 0.05) r[3] = NAN;                       // some missing values
    r[5] = static_cast<float>(static_cast<int>(rnd() * 12));  // categorical, 12 levels
    double cat_effect = (static_cast<int>(r[5]) % 3 == 0) ? 2.0 : -1.0;
    double s = r[0] * r[1] + (r[2] > 1 ? 3 : -2) + 0.5 * r[4] * r[4] + cat_effect + rnd();
    y[i] = s > 2.0 ? 1.0f : 0.0f;
  }

  const std::string params =
      "objective=binary metric=binary_logloss num_leaves=63 learning_rate=0.1 "
      "feature_fraction=0.8 lambda_l2=1.0 "
      "min_data_in_leaf=20 categorical_feature=5 seed=42 num_threads=1 "
      "deterministic=true force_row_wise=true verbosity=-1 " + extra;

  DatasetHandle ds;
  OK(LGBM_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, rows, cols, 1, params.c_str(), nullptr, &ds));
  OK(LGBM_DatasetSetField(ds, "label", y.data(), rows, C_API_DTYPE_FLOAT32));

  BoosterHandle bst;
  OK(LGBM_BoosterCreate(ds, params.c_str(), &bst));

  auto t0 = std::chrono::steady_clock::now();
  int finished = 0;
  for (int it = 0; it < rounds && !finished; ++it) OK(LGBM_BoosterUpdateOneIter(bst, &finished));
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  int eval_len = 0;
  double eval[4] = {0};
  OK(LGBM_BoosterGetEval(bst, 0, &eval_len, eval));

  std::vector<double> pred(rows);
  int64_t pred_len = 0;
  OK(LGBM_BoosterPredictForMat(bst, x.data(), C_API_DTYPE_FLOAT32, rows, cols, 1,
                               C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &pred_len, pred.data()));

  int64_t need = 0;
  OK(LGBM_BoosterSaveModelToString(bst, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &need, nullptr));
  std::vector<char> buf(need);
  OK(LGBM_BoosterSaveModelToString(bst, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, need, &need, buf.data()));
  uint64_t h = 1469598103934665603ULL;  // FNV-1a
  for (int64_t i = 0; i < need; ++i) h = (h ^ static_cast<unsigned char>(buf[i])) * 1099511628211ULL;

  double sum = 0;
  for (int i = 0; i < rows; ++i) sum += pred[i];

  std::fprintf(stderr, "train_seconds %.3f (rows=%d cols=%d rounds=%d %s)\n", secs, rows, cols, rounds, extra.c_str());
  std::printf("eval train-binary_logloss %.17g\n", eval[0]);
  std::printf("pred[0..4] %.9g %.9g %.9g %.9g %.9g\n", pred[0], pred[1], pred[2], pred[3], pred[4]);
  std::printf("pred_sum %.12g\n", sum);
  std::printf("model_txt_bytes %lld hash %016llx\n", (long long)need, (unsigned long long)h);
  return 0;
}
