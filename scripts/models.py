"""Power and performance models.

The power model is a Random Forest, compared against a linear regression
baseline. Models are always evaluated on a workload that was left
out of training, because a forest scored on slices of programs it has already
seen mostly shows that it can remember them.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from dataset import RATES, features

RATE_COLS = ["r_" + r for r in RATES]


def forest():
    return RandomForestRegressor(n_estimators=200, max_features=0.5, random_state=0, n_jobs=2)


def X_of(d):
    return features(d[RATE_COLS].to_numpy(), d.ipc.to_numpy(), d.freq_ghz.to_numpy())


class LinearPower:
    """Baseline: least squares on activity scaled by V^2 f, plus voltage terms."""
    name = "Linear regression"

    def _x(self, X):
        n = len(RATES)
        per_cycle, ipc, freq, vdd = X[:, n:2 * n], X[:, -3], X[:, -2], X[:, -1]
        s = vdd ** 2 * freq
        return np.column_stack([per_cycle * s[:, None], ipc * s, s, vdd, vdd ** 2])

    def fit(self, d):
        self.m = LinearRegression().fit(self._x(X_of(d)), d.power_w)
        return self

    def predict(self, X):
        return self.m.predict(self._x(X))


class ForestPower:
    """Random Forest predicting watts directly."""
    name = "Random Forest"

    def fit(self, d):
        self.m = forest().fit(X_of(d), d.power_w)
        return self

    def predict(self, X):
        return self.m.predict(X)


POWER_MODELS = [LinearPower, ForestPower]


class SpeedModel:
    """Predicts how time per instruction changes from one frequency to another.

    The target is time(new frequency) / time(current frequency), which is
    f_current / f_new for pure compute and 1 for pure waiting on memory.
    """

    def fit(self, pairs):
        self.m = forest().fit(pairs["X"], pairs["ratio"])
        return self

    @staticmethod
    def pairs(d):
        """Every slice seen at one frequency, matched with the same slice at every other."""
        t = d.set_index(["workload", "slice", "freq_ghz"]).sort_index()
        a = d[["workload", "slice", "freq_ghz"]].merge(
            d[["workload", "slice", "freq_ghz", "time_s", "instructions"]],
            on=["workload", "slice"], suffixes=("", "_to"))
        src = t.loc[list(zip(a.workload, a["slice"], a.freq_ghz))]
        tpi_from = (src.time_s / src.instructions).to_numpy()
        tpi_to = (a.time_s / a.instructions).to_numpy()
        X = np.column_stack([features(src[RATE_COLS].to_numpy(), src.ipc.to_numpy(), a.freq_ghz),
                             a.freq_ghz_to])
        # time_to / time_from lies between f_from/f_to (all compute) and 1 (all memory)
        return {"X": X, "ratio": tpi_to / tpi_from, "from": a.freq_ghz.to_numpy(),
                "to": a.freq_ghz_to.to_numpy()}

    def predict(self, X):
        return self.m.predict(X)
