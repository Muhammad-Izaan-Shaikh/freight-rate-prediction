"""Time-ordered backtests that copy the real task: train on months up to M, predict the
next two months (the validation file is Nov-Dec, two months after the Oct cut-off)."""
import numpy as np
import pandas as pd

from model import RateModel
from prep import Cleaner, drop_bad_labels


def mape(y, p):
    return float(np.mean(np.abs(y - p) / y) * 100)


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate per mile for the equipment type, times distance."""
    rpm = (train["posted_rate"] / train["distance"]).groupby(train["equipment"]).median()
    return test["equipment"].map(rpm).to_numpy() * test["distance"].to_numpy()


def run(raw: pd.DataFrame, last_months=(5, 6, 7, 8)) -> pd.DataFrame:
    rows = []
    for last in last_months:
        fit_raw = raw[raw["date"].dt.month <= last]
        test_raw = raw[raw["date"].dt.month.isin([last + 1, last + 2])]
        cleaner = Cleaner().fit(fit_raw)
        fit = drop_bad_labels(cleaner.transform(fit_raw))
        test = drop_bad_labels(cleaner.transform(test_raw))
        model = RateModel().fit(fit)
        y = test["posted_rate"].to_numpy()
        preds = {
            "Baseline: rate per mile x distance": baseline(fit, test),
            "Tree model only (route, weight, equipment)": model.predict_structural(test),
            "Tree model + market adjustment (final)": model.predict(test),
        }
        for name, p in preds.items():
            rows.append({
                "train_months": f"Jan-{pd.Timestamp(2025, last, 1):%b}",
                "test_months": f"{pd.Timestamp(2025, last + 1, 1):%b}-{pd.Timestamp(2025, last + 2, 1):%b}",
                "model": name, "MAPE_%": round(mape(y, p), 2), "MAE_$": round(mae(y, p), 1), "rows": len(test),
            })
    return pd.DataFrame(rows)


def unseen_cities(raw: pd.DataFrame, n_cities: int = 8, seed: int = 0) -> dict:
    """The validation file has 8 cities the training data never shows. Hide 8 cities from
    training and score loads that touch them, against loads between known cities."""
    rng = np.random.default_rng(seed)
    hidden = set(rng.choice(sorted(raw["pickup"].unique()), n_cities, replace=False))
    touches = lambda d: d["pickup"].isin(hidden) | d["delivery"].isin(hidden)
    fit_raw = raw[(raw["date"].dt.month <= 8) & ~touches(raw)]
    test_raw = raw[raw["date"].dt.month.isin([9, 10])]
    cleaner = Cleaner().fit(fit_raw)
    model = RateModel().fit(drop_bad_labels(cleaner.transform(fit_raw)))
    test = drop_bad_labels(cleaner.transform(test_raw))
    new, known = test[touches(test)], test[~touches(test)]
    return {
        "hidden_cities": sorted(hidden),
        "MAPE_%_loads_touching_hidden_cities": round(mape(new["posted_rate"].to_numpy(), model.predict(new)), 2),
        "MAPE_%_loads_between_known_cities": round(mape(known["posted_rate"].to_numpy(), model.predict(known)), 2),
        "rows_hidden": len(new),
    }
