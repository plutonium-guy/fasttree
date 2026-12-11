/* fasttree engine shim: a thin C interface over the XGBoost and LightGBM C APIs.
 * Every int-returning call returns 0 on success and -1 on error, with the
 * message available from ft_last_error(). No call throws across this boundary. */
#ifndef FASTTREE_FT_API_H_
#define FASTTREE_FT_API_H_

#ifdef __cplusplus
extern "C" {
#endif

enum { FT_XGBOOST = 0, FT_LIGHTGBM = 1 };

/* Message of the most recent failed call; "" if none. */
const char* ft_last_error(void);

/* Library version of the engine, e.g. "3.4.2"; NULL (and ft_last_error set) for an unknown engine. */
const char* ft_engine_version(int engine);

#ifdef __cplusplus
}
#endif

#endif /* FASTTREE_FT_API_H_ */
