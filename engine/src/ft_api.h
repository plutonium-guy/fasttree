/* fasttree engine shim: a thin C interface over the XGBoost and LightGBM C APIs.
 * Every int-returning call returns 0 on success and -1 on error, with the
 * message available from ft_last_error(). No call throws across this boundary. */
#ifndef FASTTREE_FT_API_H_
#define FASTTREE_FT_API_H_

#ifdef __cplusplus
extern "C" {
#endif

enum { FT_XGBOOST = 0, FT_LIGHTGBM = 1 };
typedef struct FtDataset FtDataset;
typedef struct FtBooster FtBooster;

/* Message of the most recent failed call on this thread; "" if none. */
const char* ft_last_error(void);

/* Library version of the engine, e.g. "3.4.2"; NULL (and ft_last_error set) for an unknown engine. */
const char* ft_engine_version(int engine);

/* Threads every later call may use; returns the count now in use. The single-threaded build always
   uses 1. Call it before anything else in the threaded build: it cannot exceed the threads the
   module was started with. */
int ft_set_threads(int threads);

/* LightGBM only: the max_bin the next training datasets are binned with (0 = the library's 255).
   Takes effect for datasets created after the call; XGBoost ignores it. */
void ft_set_max_bin(int max_bin);

/* data: row-major rows*cols float32, NaN = missing. labels may be NULL (predict-only).
   cat_idx: column indexes holding integer category codes. reference: the training
   dataset when creating a validation dataset (NULL otherwise). The shim copies what it needs;
   the caller may free data/labels after the call returns.
   A dataset may be freed while a booster still uses it: the booster keeps what it needs. */
int ft_dataset_create(int engine, const float* data, int rows, int cols,
                      const float* labels, const int* cat_idx, int n_cat,
                      const FtDataset* reference, FtDataset** out);
/* Like ft_dataset_create, for the rows row_idx[0..rows) of a larger row-major matrix of data_rows
   rows, so a caller with one matrix and several subsets of it uploads the matrix once. labels (and
   later weights) are for the chosen rows, in row_idx order. keep_raw = 0 marks a training-only
   dataset with labels: the engine may let go of its raw values once binned, and predicting it fails. */
int ft_dataset_create_rows(int engine, const float* data, int data_rows, int cols,
                           const int* row_idx, int rows, const float* labels,
                           const int* cat_idx, int n_cat, const FtDataset* reference,
                           int keep_raw, FtDataset** out);
/* Gives every row of a dataset with labels a weight (rows floats, all positive). Call it before
   the dataset is used to create a booster or set as a validation set. Weighted rows count that
   much more in training and in the validation metric. */
int ft_dataset_set_weights(FtDataset*, const float* weights, int rows);
void ft_dataset_free(FtDataset*);

/* params: "key=value" pairs separated by '\n', in the engine's own parameter names.
   train must have labels. */
int ft_booster_create(int engine, const FtDataset* train, const char* params, FtBooster** out);
int ft_booster_set_valid(FtBooster*, const FtDataset* valid);
int ft_booster_update(FtBooster*);                       /* one boosting round */
int ft_booster_eval(FtBooster*, double* out);            /* first eval metric on the valid set */
int ft_booster_num_outputs(const FtBooster*, int* out);  /* 1, or number of classes */
/* num_iteration: 0 = all rounds. out: rows*num_outputs doubles, row-major.
   Regression: value. Binary: P(class 1). Multiclass: one probability per class. */
int ft_booster_predict(FtBooster*, const FtDataset* data, int num_iteration,
                       double* out, int out_len);
/* Why each row got its prediction (exact TreeSHAP from the library itself).
   out: rows * num_outputs * (cols + 1) doubles, row-major: for every row and output, one
   amount per feature and then the base value. The amounts are in the model's raw score
   (the value for regression, log-odds for classification) and add up to the raw prediction. */
int ft_booster_contrib(FtBooster*, const FtDataset* data, int num_iteration,
                       double* out, int out_len);
/* Total gain per feature (sum over all splits on it); out has cols entries, 0 = unused. */
int ft_booster_importance_gain(FtBooster*, double* out, int cols);
/* Native model text: XGBoost JSON / LightGBM text. Pointer valid until next call on this booster. */
int ft_booster_save(FtBooster*, const char** out, int* out_len);
/* A loaded booster can predict, report importance and save; it cannot train or evaluate. */
int ft_booster_load(int engine, const char* buf, int len, FtBooster** out);
void ft_booster_free(FtBooster*);

#ifdef __cplusplus
}
#endif

#endif /* FASTTREE_FT_API_H_ */
