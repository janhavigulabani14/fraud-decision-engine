"""Ways to score a payment, from simple rules to boosted trees."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from fraud.features import NAMES, feature_columns


def signed_log(x):
    """Squash long tails, keeping the sign."""
    return np.sign(x) * np.log1p(np.abs(x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrated:
    """Shared step: make a score of 0.30 mean "about 30% of these are fraud".

    The dollar decisions multiply this probability by an amount, so it has to
    be honest, not only well ordered. Two numbers are fitted on validation.
    """
    calibrator = None

    def calibrate(self, frame: pd.DataFrame):
        self.calibrator = LogisticRegression().fit(logit(self.raw(frame)), frame["isFraud"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(logit(self.raw(frame)))[:, 1]


class GuessedRules(Calibrated):
    """Fraud rules written from common sense, before looking at any data.

    Each rule is worth the fraud rate it had in
    training, and a payment scores as high as the worst rule it breaks.
    """

    def fit(self, frame):
        good = frame[frame["isFraud"] == 0]
        self.big = good["TransactionAmt"].quantile(0.95)
        self.far = good["dist1"].quantile(0.95)
        hits, fraud = self.hits(frame), frame["isFraud"]
        self.worth = {name: float(fraud[hits[name]].mean()) if hits[name].any() else 0.0 for name in hits}
        self.otherwise = float(fraud[~hits.any(axis=1)].mean())
        return self

    def hits(self, frame) -> pd.DataFrame:
        return pd.DataFrame({
            "3+ purchases in the last hour": frame["count_1h"] >= 3,
            "Amount is 4x this card's average": frame["amount_vs_usual"] >= 4,
            "New card and a large amount": (frame["past_count"] == 0) & (frame["TransactionAmt"] > self.big),
            "Unusually long distance": frame["dist1"] > self.far,
            "Buyer and recipient emails differ": frame["same_email"] == 0,
        })

    def raw(self, frame):
        hits = self.hits(frame)
        worth = hits.to_numpy() * np.array([self.worth[name] for name in hits])
        return np.maximum(worth.max(axis=1), self.otherwise)


class SimpleRules(Calibrated):
    """The fair opponent: a dozen rules found in the training data.

    A small decision tree is a short list of "if this and this" rules. It only
    uses facts with a plain meaning, as an analyst writing rules would.
    """

    def fit(self, frame):
        named = [c for c in NAMES if c != "addr1"]
        self.numbers = [c for c in named if pd.api.types.is_numeric_dtype(frame[c])]
        self.text = [c for c in named if c not in self.numbers]
        self.encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500,
                                     sparse_output=False, dtype="float32").fit(self.words(frame))
        self.tree = DecisionTreeClassifier(max_leaf_nodes=12, min_samples_leaf=200, random_state=7)
        self.tree.fit(self.ready(frame), frame["isFraud"])
        return self

    def words(self, frame):
        return frame[self.text].astype(object).where(frame[self.text].notna(), "missing")

    def ready(self, frame):
        return np.hstack([frame[self.numbers].to_numpy("float32"), self.encoder.transform(self.words(frame))])

    def raw(self, frame):
        return self.tree.predict_proba(self.ready(frame))[:, 1]

    def describe(self) -> str:
        names = self.numbers + list(self.encoder.get_feature_names_out(self.text))
        return export_text(self.tree, feature_names=names, show_weights=True, max_depth=12)


class Logistic(Calibrated):
    def fit(self, frame):
        numbers, text = feature_columns(frame)
        numbers = [c for c in numbers if frame[c].notna().any()]
        self.columns = numbers + text
        self.pipe = make_pipeline(
            ColumnTransformer([
                ("numbers", make_pipeline(FunctionTransformer(signed_log),
                                          SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler()), numbers),
                ("text", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), text),
            ]),
            LogisticRegression(max_iter=300))
        self.pipe.fit(self.ready(frame), frame["isFraud"])
        return self

    def ready(self, frame):
        table = frame[self.columns].copy()
        for name in table.columns.difference(table.select_dtypes("number").columns):
            table[name] = table[name].astype(object).where(table[name].notna(), "missing")
        return table

    def raw(self, frame):
        return self.pipe.predict_proba(self.ready(frame))[:, 1]


class Boosted(Calibrated):
    """Gradient boosted trees. Handles gaps in the data without filling them in."""

    def __init__(self, seed: int = 7):
        self.seed = seed

    def fit(self, frame):
        numbers, text = feature_columns(frame)
        # Stop adding trees when the newest tenth of training stops improving.
        # A random tenth would share cards with the rest and stop too late.
        cut = int(len(frame) * 0.9)
        old, new = frame.iloc[:cut], frame.iloc[cut:]
        numbers = [c for c in numbers if old[c].notna().any()]      # drop empty columns
        self.numbers, self.text, self.columns = numbers, text, numbers + text
        self.encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=np.nan,
            encoded_missing_value=np.nan, min_frequency=50, max_categories=100, dtype="float32")
        self.encoder.fit(old[text].astype(object))
        self.trees = HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=800, max_leaf_nodes=63, min_samples_leaf=100,
            l2_regularization=5.0, max_features=0.5, early_stopping=True, n_iter_no_change=40,
            categorical_features=[False] * len(numbers) + [True] * len(text),
            random_state=self.seed)
        self.trees.fit(self.ready(old), old["isFraud"], X_val=self.ready(new), y_val=new["isFraud"])
        # What a normal payment looks like, for explaining one unusual payment.
        good = frame[frame["isFraud"] == 0]
        self.typical = {c: good[c].median() for c in numbers}
        self.typical |= {c: good[c].mode(dropna=False).iloc[0] for c in text}
        return self

    def ready(self, frame) -> np.ndarray:
        return np.hstack([frame[self.numbers].to_numpy("float32"),
                          self.encoder.transform(frame[self.text].astype(object))])

    def raw(self, frame):
        return self.trees.predict_proba(self.ready(frame))[:, 1]

    def explain(self, row: pd.DataFrame, top: int = 5) -> pd.DataFrame:
        """Which facts raised this score most?

        Replace one fact at a time with its normal value and see how far the
        score falls. Simple to explain, but it can miss facts that only matter
        together.
        """
        trials = pd.concat([row[self.columns]] * (len(self.columns) + 1), ignore_index=True)
        for i, name in enumerate(self.columns, start=1):
            column = trials[name].copy()
            column.iloc[i] = self.typical[name]
            trials[name] = column
        scores = self.predict(trials)
        table = pd.DataFrame({"feature": self.columns, "value": row[self.columns].iloc[0].to_numpy(),
                              "adds": scores[0] - scores[1:]})
        table = table[table["adds"] > 0.001]
        return table.sort_values("adds", ascending=False).head(top).reset_index(drop=True)


MODELS = {"guessed rules": GuessedRules, "simple rules": SimpleRules, "logistic regression": Logistic, "boosted trees": Boosted}
