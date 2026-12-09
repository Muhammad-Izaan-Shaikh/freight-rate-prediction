"""Loading, cleaning and feature building, shared by training and prediction."""
import numpy as np
import pandas as pd

EARTH_MI = 3958.8
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
# A road distance this many times the straight-line distance is a data error (the clean
# data sits at 1.06 to 1.45; the median is 1.18).
MAX_ROAD_RATIO = 1.45
# Rate-per-mile outside this band is treated as a mislabelled rate (about 1.4% of rows).
RPM_BAND = (1.2, 4.0)


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_MI * np.arcsin(np.sqrt(h))


def bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return np.degrees(np.arctan2(x, y))


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("pickup", "delivery", "equipment"):
        df[col] = df[col].astype(str).str.strip()
    return df


class Cleaner:
    """Learns fill values on the training data only, then applies them to any frame."""

    def fit(self, train: pd.DataFrame):
        w = train["weight"].abs()
        self.weight_by_equipment = w.groupby(train["equipment"]).median().to_dict()
        self.weight_overall = float(w.median())
        self.market_overall = float(train["market_index"].median())
        hav = haversine(train.pickup_lat, train.pickup_lon, train.delivery_lat, train.delivery_lon)
        ratio = train["distance"] / hav
        self.road_ratio = float(ratio[ratio < MAX_ROAD_RATIO].median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # 1. Negative weights are sign errors: their magnitudes match the positive ones.
        df["weight_was_negative"] = (df["weight"] < 0).astype(int)
        df["weight"] = df["weight"].abs()
        # 2. Missing weight: the median for that equipment type.
        df["weight_missing"] = df["weight"].isna().astype(int)
        df["weight"] = df["weight"].fillna(df["equipment"].map(self.weight_by_equipment)).fillna(self.weight_overall)
        # 3. Missing market index: it is a market-wide daily value (spread within a day is
        #    about 0.025), so use that day's mean from the same file.
        df["market_missing"] = df["market_index"].isna().astype(int)
        day_mean = df.groupby("date")["market_index"].transform("mean")
        df["market_index"] = df["market_index"].fillna(day_mean).fillna(self.market_overall)
        # 4. Road distance far above the straight-line distance is a recording error;
        #    replace it with the straight-line distance times the usual road ratio.
        df["straight_mi"] = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
        bad = df["distance"] > df["straight_mi"] * MAX_ROAD_RATIO
        df["distance_fixed"] = bad.astype(int)
        df.loc[bad, "distance"] = df.loc[bad, "straight_mi"] * self.road_ratio
        return df


def drop_bad_labels(df: pd.DataFrame) -> pd.DataFrame:
    rpm = df["posted_rate"] / df["distance"]
    return df[(rpm >= RPM_BAND[0]) & (rpm <= RPM_BAND[1])].copy()


# Route, size and equipment only. Market index and quote signal are handled separately
# (see model.py): their link to the rate moves over time, so a tree model that sees them
# learns this year's calendar instead of the market.
FEATURES = [
    "distance", "log_distance", "straight_mi", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "bearing", "weight", "equipment_code",
]


def features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["distance"] = df["distance"]
    out["log_distance"] = np.log(df["distance"])
    out["straight_mi"] = df["straight_mi"]
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        out[c] = df[c]
    out["bearing"] = bearing(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    out["weight"] = df["weight"]
    out["equipment_code"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}).astype(int)
    return out[FEATURES]
