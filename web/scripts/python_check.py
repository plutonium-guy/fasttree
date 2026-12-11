"""Load the raw models exported by `npm run export-models` in the official Python
xgboost / lightgbm packages and compare predictions with the WASM ones."""
import json
import sys
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import xgboost

TOL = 1e-6
OUT = Path(__file__).parent / "out"


def main() -> int:
    meta = json.loads((OUT / "meta.json").read_text())
    cat = set(meta["catIdx"])
    ftypes = ["c" if i in cat else "q" for i in range(meta["cols"])]
    failed = 0
    count = 0
    print(f"xgboost {xgboost.__version__}, lightgbm {lightgbm.__version__}, numpy {np.__version__}")
    for task in meta["tasks"]:
        X = pd.read_csv(OUT / f"X.{task}.csv").to_numpy(dtype=np.float64)  # empty cell -> NaN
        k = meta["numClass"][task] if task == "multiclass" else 1
        for engine in meta["engines"]:
            path = OUT / meta["models"][f"{task}.{engine}"]
            expected = pd.read_csv(OUT / f"pred.{task}.{engine}.csv", header=None).to_numpy(dtype=np.float64)
            if engine == "xgboost":
                b = xgboost.Booster()
                b.load_model(str(path))
                dm = xgboost.DMatrix(X, missing=np.nan, feature_types=ftypes, enable_categorical=True)
                got = b.predict(dm)
            else:
                got = lightgbm.Booster(model_file=str(path)).predict(X)
            got = np.asarray(got, dtype=np.float64).reshape(len(X), k)
            diff = float(np.max(np.abs(got - expected)))
            ok = diff <= TOL
            failed += 0 if ok else 1
            count += 1
            print(f"{task:<10} {engine:<8} max abs diff {diff:.3e} {'ok' if ok else 'FAIL'}")
    if failed:
        print(f"python check FAILED: {failed} of {count} models differ by more than {TOL}")
        return 1
    print(f"python check ok: {count} models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
