"""End to end: backtest, train on all labelled data, write both prediction files.

    python src/run.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import backtest
from model import RateModel
from prep import Cleaner, drop_bad_labels, haversine, load

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"


def quality_report(raw: pd.DataFrame, cleaner: Cleaner) -> dict:
    clean = cleaner.transform(raw)
    rpm = clean["posted_rate"] / clean["distance"]
    return {
        "rows": len(raw),
        "negative_weight": int((raw["weight"] < 0).sum()),
        "missing_weight": int(raw["weight"].isna().sum()),
        "missing_market_index": int(raw["market_index"].isna().sum()),
        "distance_far_above_straight_line": int(clean["distance_fixed"].sum()),
        "rate_per_mile_outside_band": int(((rpm < 1.2) | (rpm > 4.0)).sum()),
    }


def main():
    OUT.mkdir(exist_ok=True)
    raw = load(DATA / "train_test.csv")
    val_raw = load(DATA / "validation.csv")

    bt = backtest.run(raw)
    bt.to_csv(OUT / "backtest.csv", index=False)
    summary = bt.groupby("model", sort=False)[["MAPE_%", "MAE_$"]].mean().round(2)
    unseen = backtest.unseen_cities(raw)
    print(bt.to_string(index=False), "\n\nmean over the four backtests:\n", summary, "\n\n", unseen)

    cleaner = Cleaner().fit(raw)
    quality = quality_report(raw, cleaner)
    quality["validation_new_cities"] = sorted((set(val_raw["pickup"]) | set(val_raw["delivery"])) - (set(raw["pickup"]) | set(raw["delivery"])))
    train = drop_bad_labels(cleaner.transform(raw))
    model = RateModel().fit(train)

    # Final predictions, in the template's row order.
    val = cleaner.transform(val_raw)
    val["predicted_rate"] = model.predict(val).round(2)
    template = pd.read_csv(DATA / "validation_predictions_template.csv")[["load_id"]]
    preds = template.merge(val[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert preds["predicted_rate"].notna().all() and len(preds) == 12_000
    preds.to_csv(ROOT / "validation_predictions.csv", index=False)

    # December chart: one fixed load, only the date changes. The inputs carry no market index,
    # so each day uses that day's mean market index from the validation file.
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    coords = raw.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
    p, d = coords.loc[dec["pickup"].iloc[0]], coords.loc[dec["delivery"].iloc[0]]
    load_rows = pd.DataFrame({
        "date": pd.to_datetime(dec["date"]), "pickup_lat": p.pickup_lat, "pickup_lon": p.pickup_lon,
        "delivery_lat": d.pickup_lat, "delivery_lon": d.pickup_lon, "distance": dec["distance"].astype(float),
        "equipment": dec["equipment"], "weight": dec["weight"].astype(float),
    })
    load_rows["straight_mi"] = haversine(load_rows.pickup_lat, load_rows.pickup_lon, load_rows.delivery_lat, load_rows.delivery_lon)
    daily_market = val_raw.groupby("date")["market_index"].mean()
    market = load_rows["date"].map(daily_market)
    assert market.notna().all(), "validation file is missing a December day"
    dec["predicted_rate"] = model.predict(load_rows, daily_market=market).round(2)
    dec.to_csv(OUT / "december_chart_inputs.csv", index=False)

    meta = {
        "market_adjustment": {"beta_per_index_point": round(model.market.beta, 4), "level": round(model.market.level, 4),
                              "recent_market_mean": round(model.market.recent_market, 4)},
        "quality": quality, "unseen_cities": unseen,
        "backtest_mean": summary.reset_index().to_dict("records"),
        "december": {"min": float(dec.predicted_rate.min()), "max": float(dec.predicted_rate.max())},
        "validation_predictions": {"min": float(preds.predicted_rate.min()), "median": float(preds.predicted_rate.median()), "max": float(preds.predicted_rate.max())},
    }
    (OUT / "run_summary.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
