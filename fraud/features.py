"""Turn raw transactions into features, using only what was known at the time."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.data import DAY, NUMBERS, TEXT, V_COLS

HISTORY = ["past_count", "count_1h", "count_24h", "spent_24h", "hours_since_last", "amount_vs_usual"]
EXTRA = ["hour", "cents", "same_email"]

# Plain names, for the app and for whoever reviews a payment.
NAMES = {
    "TransactionAmt": "Amount", "past_count": "Earlier purchases on this card",
    "count_1h": "Purchases in the last hour", "count_24h": "Purchases in the last 24 hours",
    "spent_24h": "Spent in the last 24 hours", "hours_since_last": "Hours since last purchase",
    "amount_vs_usual": "Amount compared with this card's average", "hour": "Hour of day",
    "cents": "Cents part of the price", "same_email": "Buyer and recipient email providers match",
    "dist1": "Distance (dist1)", "ProductCD": "Product type",
    "P_emaildomain": "Buyer's email provider", "R_emaildomain": "Recipient's email provider",
    "card4": "Card network", "card6": "Debit or credit", "addr1": "Billing region",
    "D1": "Days since card first seen (D1)",
}


def card_key(frame: pd.DataFrame) -> pd.Series:
    """Best guess at "the same card". The data has no card ID.

    D1 appears to count days since the card was first used, so (day - D1) stays
    the same for one card. Adding card1 and the billing region makes it fairly
    specific. This idea comes from the competition's winning team.
    """
    first_day = (frame["TransactionDT"] // DAY) - frame["D1"]
    parts = pd.DataFrame({"card": frame["card1"], "area": frame["addr1"], "first": first_day})
    key = parts.fillna(-999).groupby(["card", "area", "first"], sort=False).ngroup()
    # Without D1 we would merge strangers, so treat the row as a card of its own.
    alone = frame["D1"].isna().to_numpy()
    return pd.Series(np.where(alone, -1 - np.arange(len(frame)), key), index=frame.index)


def add_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Card history up to, and never including, the current transaction.

    Expects rows in time order. It uses past behaviour but never past fraud
    labels: a chargeback can take months, so they would not be known yet.
    """
    if not frame["TransactionDT"].is_monotonic_increasing:
        raise ValueError("Sort by TransactionDT first")
    out = frame.copy()
    key = card_key(out).to_numpy()
    order = np.argsort(key, kind="stable")      # group cards, keep time order inside
    k = key[order]
    t = out["TransactionDT"].to_numpy()[order].astype("float64")
    amount = out["TransactionAmt"].to_numpy()[order].astype("float64")
    n = len(k)
    position = np.arange(n)
    new_card = np.r_[True, k[1:] != k[:-1]]
    start = np.maximum.accumulate(np.where(new_card, position, 0))
    spent = np.r_[0.0, np.cumsum(amount)]       # spent[i] = total before row i

    # Shift each card onto its own stretch of the time line, so that one sorted
    # search finds "first row of this card inside the window" for every row.
    # Whole-second times stay exact at this size.
    span = t.max() - t.min() + 2 * DAY
    line = (t - t.min()) + np.cumsum(new_card) * span
    first_1h = np.searchsorted(line, line - 3_600, side="left")
    first_24h = np.searchsorted(line, line - DAY, side="left")

    past = position - start
    average = np.divide(spent[position] - spent[start], past, out=np.full(n, np.nan), where=past > 0)
    gap = np.r_[np.nan, np.diff(t)] / 3_600
    columns = {
        "past_count": past, "count_1h": position - first_1h, "count_24h": position - first_24h,
        "spent_24h": spent[position] - spent[first_24h],
        "hours_since_last": np.where(past > 0, gap, np.nan), "amount_vs_usual": amount / average,
    }
    for name, values in columns.items():
        result = np.empty(n)
        result[order] = values
        out[name] = result
    out["hour"] = (out["TransactionDT"] // 3_600) % 24
    out["cents"] = (out["TransactionAmt"] % 1).round(2)
    both = out["P_emaildomain"].notna() & out["R_emaildomain"].notna()
    out["same_email"] = np.where(both, (out["P_emaildomain"] == out["R_emaildomain"]) * 1.0, np.nan)
    return out


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    # card1, card2 and addr1 are ID-like codes, but large groups of them are informative.
    numbers = NUMBERS + HISTORY + EXTRA + [c for c in V_COLS if c in frame.columns]
    return numbers, TEXT
