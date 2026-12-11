// THROWAWAY SPIKE: train XGBoost through its C API on synthetic data,
// print timing, eval metric, predictions and a hash of the saved model.
#include <xgboost/c_api.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define OK(call)                                                     \
  if ((call) != 0) {                                                 \
    std::fprintf(stderr, "XGB error: %s\n", XGBGetLastError());      \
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

  std::vector<float> x(static_cast<size_t>(rows) * cols), y(rows);
  for (int i = 0; i < rows; ++i) {
    float* r = &x[static_cast<size_t>(i) * cols];
    for (int j = 0; j < cols; ++j) r[j] = static_cast<float>(rnd() * 10 - 5);
    if (rnd() < 0.05) r[3] = NAN;  // some missing values
    double s = r[0] * r[1] + (r[2] > 1 ? 3 : -2) + 0.5 * r[4] * r[4] + rnd();
    y[i] = s > 2.0 ? 1.0f : 0.0f;
  }

  DMatrixHandle dm;
  OK(XGDMatrixCreateFromMat(x.data(), rows, cols, NAN, &dm));
  OK(XGDMatrixSetFloatInfo(dm, "label", y.data(), rows));

  BoosterHandle bst;
  OK(XGBoosterCreate(&dm, 1, &bst));
  const char* params[][2] = {
      {"objective", "binary:logistic"}, {"tree_method", "hist"},
      {"max_depth", "6"},               {"eta", "0.1"},
      {"subsample", "0.8"},             {"colsample_bytree", "0.8"},
      {"lambda", "1.0"},                {"seed", "42"},
      {"nthread", "1"},                 {"eval_metric", "logloss"}};
  for (auto& p : params) OK(XGBoosterSetParam(bst, p[0], p[1]));

  auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < rounds; ++it) OK(XGBoosterUpdateOneIter(bst, it, dm));
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const char* names[] = {"train"};
  const char* eval;
  OK(XGBoosterEvalOneIter(bst, rounds - 1, &dm, names, 1, &eval));

  bst_ulong shape_dim;
  const bst_ulong* shape;
  const float* pred;
  OK(XGBoosterPredictFromDMatrix(
      bst, dm, R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":0,"strict_shape":false})",
      &shape, &shape_dim, &pred));

  bst_ulong len;
  const char* buf;
  OK(XGBoosterSaveModelToBuffer(bst, R"({"format":"json"})", &len, &buf));
  uint64_t h = 1469598103934665603ULL;  // FNV-1a
  for (bst_ulong i = 0; i < len; ++i) h = (h ^ static_cast<unsigned char>(buf[i])) * 1099511628211ULL;

  double sum = 0;
  for (int i = 0; i < rows; ++i) sum += pred[i];

  std::fprintf(stderr, "train_seconds %.3f (rows=%d cols=%d rounds=%d)\n", secs, rows, cols, rounds);
  std::printf("eval %s\n", eval);
  std::printf("pred[0..4] %.9g %.9g %.9g %.9g %.9g\n", pred[0], pred[1], pred[2], pred[3], pred[4]);
  std::printf("pred_sum %.12g\n", sum);
  std::printf("model_json_bytes %llu hash %016llx\n", (unsigned long long)len, (unsigned long long)h);
  return 0;
}
