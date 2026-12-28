"""Load the transactions, make a practice sample, and split by time."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86_400
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
V_COLS = [f"V{i}" for i in range(1, 340)]
TEXT = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", *M_COLS]
NUMBERS = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2",
           "dist1", "dist2", *C_COLS, *D_COLS]
KEYS = ["TransactionID", "isFraud", "TransactionDT"]
FILE = "train_transaction.csv"


def load(raw: Path, with_v: bool = False) -> pd.DataFrame:
    """Read Kaggle's train_transaction.csv, from the folder or a zip inside it.

    The 339 V columns are skipped by default. Nobody outside the data provider
    knows what they mean, so a person reviewing a payment could not use them.
    """
    numbers = NUMBERS + (V_COLS if with_v else [])
    types = {"TransactionID": "int64", "isFraud": "int8", "TransactionDT": "int64"}
    types |= {c: "float32" for c in numbers} | {c: "str" for c in TEXT}
    options = {"usecols": KEYS + numbers + TEXT, "dtype": types}
    # Some browsers unzip downloads by themselves, so look in subfolders too.
    for path in sorted(raw.rglob(FILE)):
        return tidy(pd.read_csv(path, **options))
    for path in sorted(raw.rglob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            if FILE in archive.namelist():
                with archive.open(FILE) as handle:
                    return tidy(pd.read_csv(handle, **options))
    raise SystemExit(
        f"Could not find {FILE} in {raw}/. Download it from Kaggle (see README), "
        "or try the project on practice data: python run.py train --sample")


def tidy(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)


def time_split(frame: pd.DataFrame, train: float = 0.6, validation: float = 0.2):
    """Oldest 60% to train, next 20% to make choices, newest 20% as the exam."""
    first = frame["TransactionDT"].quantile(train)
    second = frame["TransactionDT"].quantile(train + validation)
    when = frame["TransactionDT"]
    return (frame[when <= first], frame[(when > first) & (when <= second)], frame[when > second])


def make_sample(rows: int = 60_000, seed: int = 7) -> pd.DataFrame:
    """MADE-UP transactions with the real file's columns.

    For tests, the public demo and trying the code before downloading anything.
    The patterns are set so fraud is hard to find, though still easier than in the real file,
    but scores on this data still say nothing about real fraud.
    """
    rng = np.random.default_rng(seed)
    cards = rows // 8
    card = {
        "card1": rng.integers(1_000, 18_000, cards),
        "card2": rng.integers(100, 600, cards),
        "card3": np.full(cards, 150), "card5": rng.choice([102, 117, 166, 224, 226], cards),
        "addr1": rng.integers(100, 540, cards), "addr2": np.full(cards, 87),
        "card4": rng.choice(["visa", "mastercard", "discover"], cards, p=[.66, .3, .04]),
        "card6": rng.choice(["debit", "credit"], cards, p=[.74, .26]),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com"],
                                    cards, p=[.55, .25, .12, .08]),
    }
    usual = rng.lognormal(4.1, 0.7, cards)      # what this card normally spends
    opened = -rng.integers(0, 500, cards)       # day the card was first seen
    who = rng.integers(0, cards, rows)
    when = np.sort(rng.uniform(1, 183, rows))
    amount = usual[who] * rng.lognormal(0, 0.45, rows)

    # Most stolen cards are used once. The rest are used in a quick burst.
    bursts = int(rows * 0.035 / 1.45)
    start = rng.uniform(1, 182, bursts)
    size = np.where(rng.random(bursts) < 0.85, 1, rng.integers(2, 7, bursts))
    stolen = np.repeat(rng.integers(0, cards, bursts), size)
    fraud_when = np.repeat(start, size) + rng.uniform(0, 0.08, size.sum())
    # Later fraud uses smaller amounts, so old patterns slowly stop working.
    late = fraud_when > 120
    fraud_amount = usual[stolen] * rng.lognormal(np.where(late, 0.1, 0.4), 0.7)

    n_good, n_bad = rows, len(stolen)
    who, when = np.r_[who, stolen], np.r_[when, fraud_when]
    is_fraud = np.r_[np.zeros(n_good, int), np.ones(n_bad, int)]
    total = n_good + n_bad
    bad = is_fraud == 1
    frame = pd.DataFrame({name: values[who] for name, values in card.items()})
    frame["isFraud"] = is_fraud.astype("int8")
    frame["TransactionDT"] = (when * DAY).astype("int64")
    frame["TransactionAmt"] = np.r_[amount, fraud_amount].round(2).clip(1, 5_000)
    frame["ProductCD"] = np.where(rng.random(total) < np.where(bad, .4, .12), "C", "W")
    frame["R_emaildomain"] = np.where(rng.random(total) < np.where(bad, .35, .15),
                                      rng.choice(["gmail.com", "anonymous.com"], total), None)
    far = np.where(bad, 100, 60)
    frame["dist1"] = np.where(rng.random(total) < .4, rng.exponential(far), np.nan).round()
    frame["dist2"] = np.nan
    for i, name in enumerate(C_COLS):
        frame[name] = rng.poisson(np.where(bad & (i % 2 == 0), 2.0, 1.2)).astype(float)
    for name in D_COLS:
        frame[name] = np.where(rng.random(total) < .5, rng.exponential(80, total), np.nan).round()
    frame["D1"] = np.maximum(np.floor(when) - opened[who], 0)
    for name in M_COLS:
        value = np.where(rng.random(total) < np.where(bad, .72, .8), "T", "F")
        frame[name] = np.where(rng.random(total) < .3, None, value)
    frame = tidy(frame.assign(TransactionID=0))
    frame["TransactionID"] = np.arange(1, total + 1)
    return frame.astype({c: "float32" for c in NUMBERS})
