"""Helper module for the Retalix product discontinuation pipeline.
Kept in a .py file so saved models can be unpickled by the API."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin


class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Caps each column at an upper quantile learned on TRAINING data only.
    The quantile is estimated from a random sample (max_fit_rows) to save memory."""

    def __init__(self, upper_q=0.995, max_fit_rows=500_000, random_state=42):
        self.upper_q = upper_q
        self.max_fit_rows = max_fit_rows
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        if X.shape[0] > self.max_fit_rows:
            idx = np.random.RandomState(self.random_state).choice(
                X.shape[0], self.max_fit_rows, replace=False)
            X = X[idx]
        self.caps_ = np.nanquantile(X, self.upper_q, axis=0).astype(np.float32)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=np.float32), self.caps_)


def add_features(df):
    """Derived features from Task 3 (row-wise, so no leakage). Modifies df in place."""
    df["WeeksToRefresh"] = (-df["WeeksOut"]).astype("float32")        # -24..-1 -> 24..1
    df["PriceIsZero"] = (df["SalePriceIncVAT"] == 0).astype("int8")
    df["ZeroActuals"] = (df["ActualsPerWeek"] == 0).astype("int8")
    df["ForecastRatio"] = df["ActualsPerWeek"] / (df["ForecastPerWeek"] + 1)
    df["WeeklyRevenue"] = df["SalePriceIncVAT"] * df["ActualsPerWeek"]
    return df
