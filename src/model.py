"""Two-part rate model.

1. A gradient-boosted tree model learns the rate of a load from what does not change with
   the calendar: the route (coordinates, distance, direction), weight and equipment.
   Target: log(rate), absolute-error loss, so the few mislabelled rates that survive
   cleaning pull on it less.
2. A market adjustment moves that rate with the market:
   log(rate) = tree(load) + level + beta * (market_index - recent_market_mean)
   - beta is the effect of the daily market index, estimated within each month so the
     yearly drift in rates cannot leak into it (about +11.5% per 1.0 of index);
   - level is the mean residual of the last 60 training days, so predictions start from
     where the market was most recently rather than from the year's average.
"""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from prep import features

TREE_PARAMS = dict(
    n_estimators=1200, learning_rate=0.03, num_leaves=63, min_child_samples=30,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="l1", verbose=-1, random_state=7,
)
RECENT_DAYS = 60


@dataclass
class MarketAdjustment:
    beta: float
    level: float
    recent_market: float

    def apply(self, daily_market: pd.Series) -> np.ndarray:
        return self.level + self.beta * (daily_market.to_numpy() - self.recent_market)


class RateModel:
    def fit(self, df: pd.DataFrame):
        X, y = features(df), np.log(df["posted_rate"])
        self.tree = lgb.LGBMRegressor(**TREE_PARAMS).fit(X, y)
        resid = y - self.tree.predict(X)

        day = pd.DataFrame({"r": resid, "mi": df["market_index"], "date": df["date"]}).groupby("date").mean()
        month = day.index.to_period("M")
        within = day - day.groupby(month).transform("mean")  # remove each month's own level
        beta = float(np.polyfit(within["mi"], within["r"], 1)[0])
        recent = day[day.index > day.index.max() - pd.Timedelta(days=RECENT_DAYS)]
        self.market = MarketAdjustment(beta=beta, level=float(recent["r"].mean()), recent_market=float(recent["mi"].mean()))
        return self

    def predict(self, df: pd.DataFrame, daily_market: pd.Series | None = None) -> np.ndarray:
        """daily_market: market index per row; defaults to that day's mean in the same frame."""
        if daily_market is None:
            daily_market = df.groupby("date")["market_index"].transform("mean")
        return np.exp(self.tree.predict(features(df)) + self.market.apply(daily_market))

    def predict_structural(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.tree.predict(features(df)))
