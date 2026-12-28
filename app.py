"""Demo: streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import run
from fraud.data import DAY
from fraud.decide import (ACTIONS, APPROVE, DECLINE, REVIEW, Costs, best_cutoff, decide,
                          expected_costs, review_bar, total)
from fraud.features import NAMES

BLUE, GRAY = "#257de0", "#8a8a8a"
st.set_page_config(page_title="Fraud decision engine", layout="wide")


@st.cache_resource(show_spinner="Making practice data and training on it. This takes a few seconds...")
def practice_run() -> None:
    """Nothing trained yet, as on the public demo: build it from made-up data."""
    run.main(["train", "--sample"])


@st.cache_resource
def open_run(folder: str, changed: float):
    return (joblib.load(Path(folder) / "bundle.joblib"),
            json.loads((Path(folder) / "results.json").read_text()),
            pd.read_csv(Path(folder) / "drift.csv"))


folders = (Path("artifacts"), Path("artifacts/sample"))
if not any((f / "bundle.joblib").exists() for f in folders):
    practice_run()
folder = next(f for f in folders if (f / "bundle.joblib").exists())
st.title("Fraud decision engine")
st.write("Approves, reviews or declines each card payment by asking which choice is likely to cost least.")
bundle, results, drift = open_run(str(folder), (folder / "bundle.joblib").stat().st_mtime)
val, test = bundle["validation"], bundle["test"]
if folder.name == "sample":
    st.warning("This demo runs on made-up payments, so its numbers say nothing about real fraud. "
               "Results on 118,000 real payments are in the project's README.")

with st.sidebar:
    st.header("What do mistakes cost?")
    st.caption("These are assumptions. Move them and every decision is made again.")
    base = Costs()
    costs = Costs(
        chargeback_fee=st.slider("Fee per missed fraud ($)", 0, 100, int(base.chargeback_fee)),
        margin=st.slider("Profit margin (%)", 1, 50, int(base.margin * 100)) / 100,
        annoyance=st.slider("Cost of upsetting a good customer ($)", 0, 100, int(base.annoyance)),
        review=st.slider("Cost of one manual review ($)", 1, 30, int(base.review)),
        review_catch=st.slider("Fraud a reviewer catches (%)", 0, 100, int(base.review_catch * 100)) / 100,
        review_share=st.slider("Payments you can review (%)", 0.0, 10.0, base.review_share * 100, 0.5) / 100)


def arrays(frame):
    return frame["isFraud"].to_numpy(), frame["TransactionAmt"].to_numpy(float)


y_val, amount_val = arrays(val)
y, amount = arrays(test)
# Cutoffs and the review bar come from the older validation period only.
bar = review_bar(val["p"], amount_val, costs) if costs.review_share else np.inf
rules_bar = review_bar(val["rules_p"], amount_val, costs) if costs.review_share else np.inf
model_cut = best_cutoff(val["p"], amount_val, y_val, costs)
action = decide(test["p"], amount, costs, bar)
plans = {
    "Approve everything": np.zeros(len(test), int),
    "Simple rules + review": decide(test["rules_p"], amount, costs, rules_bar),
    "Model, one cutoff": np.where(test["p"] >= model_cut, DECLINE, APPROVE),
    "Model, priced per payment": decide(test["p"], amount, costs),
    "Model, priced + review": action,
}
money = {name: total(a, y, amount, costs).sum() for name, a in plans.items()}

overall, one, health = st.tabs(["The whole portfolio", "One payment", "Is it still working?"])

with overall:
    nothing, rules, ours = (money[k] for k in ("Approve everything", "Simple rules + review", "Model, priced + review"))
    a, b, c, d = st.columns(4)
    a.metric("Total cost of fraud and mistakes", f"${ours:,.0f}")
    b.metric("Saved vs. rules + review", f"{1 - ours / rules:.0%}" if rules else "n/a")
    c.metric("Good customers declined", f"{(action[y == 0] == DECLINE).mean():.2%}")
    d.metric("Sent to a person", f"{(action == REVIEW).mean():.1%}")
    st.subheader(f"What each approach costs over {results['test_days']} days")
    table = pd.DataFrame({"approach": money.keys(), "cost": money.values()})
    table["label"] = table["cost"].map("${:,.0f}".format)
    bars = alt.Chart(table).encode(
        y=alt.Y("approach:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=13)),
        x=alt.X("cost:Q", title="Fraud losses + lost sales + review time ($)", axis=alt.Axis(tickCount=5)),
        tooltip=[alt.Tooltip("approach:N", title="Approach"), alt.Tooltip("label:N", title="Cost")])
    fill = alt.condition(alt.datum.approach == "Model, priced + review", alt.value(BLUE), alt.value(GRAY))
    st.altair_chart(bars.mark_bar(size=22, cornerRadiusEnd=4).encode(color=fill)
                    + bars.mark_text(align="left", dx=6, fontSize=13, color=GRAY).encode(text="label:N"),
                    width="stretch", height=260)
    st.caption(f"{len(test):,} payments from the newest period, which the model never trained on. "
               "Cutoffs were set on an older period.")

with one:
    kinds = {"Declined": action == DECLINE, "Sent to review": action == REVIEW,
             "Approved": action == APPROVE, "Fraud it missed": (action == APPROVE) & (y == 1),
             "Good customers it declined": (action == DECLINE) & (y == 0)}
    left, right = st.columns(2)
    kind = left.selectbox("Show me a payment that was", list(kinds))
    choices = np.flatnonzero(kinds[kind])
    if not len(choices):
        st.info("No payments like that with these costs.")
    else:
        number = right.number_input(f"Which one? (1 to {len(choices):,})", 1, len(choices), 1)
        i = int(choices[number - 1])
        row = test.iloc[[i]]
        p = float(row["p"].iloc[0])
        price = expected_costs([p], [amount[i]], costs)[0]
        a, b, c, d = st.columns(4)
        a.metric("Decision", ACTIONS[action[i]].capitalize())
        b.metric("Amount", f"${amount[i]:,.2f}")
        c.metric("Chance of fraud", f"{p:.1%}")
        d.metric("What it turned out to be", "Fraud" if y[i] else "Good")
        left, right = st.columns(2)
        left.subheader("Expected cost of each choice")
        left.dataframe(pd.DataFrame({"Choice": [n.capitalize() for n in ACTIONS],
                                     "Expected cost": [f"${v:,.2f}" for v in price]}), hide_index=True)
        if action[i] != REVIEW and price[REVIEW] == price.min():
            left.caption("Review looks cheapest here, but reviewers have limited time and other "
                         "payments would gain more from it.")
        right.subheader("What pushed the score up")
        why = bundle["model"].explain(row)
        if why.empty:
            right.write("Nothing stands out. This looks like a normal payment.")
        else:
            right.dataframe(pd.DataFrame({
                "Fact": [NAMES.get(f, f) for f in why["feature"]],
                "Value": [f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, (int, float, np.number))
                          and not pd.isna(v) else ("missing" if pd.isna(v) else str(v)) for v in why["value"]],
                "Adds": [f"+{v * 100:.1f} points" for v in why["adds"]]}), hide_index=True)
            right.caption("Each fact is swapped for its usual value to see how far the score falls. "
                          "These don't add up to the total.")

with health:
    week = (test["TransactionDT"].to_numpy() - test["TransactionDT"].min()) // (7 * DAY) + 1
    ours, none = total(action, y, amount, costs), total(plans["Approve everything"], y, amount, costs)
    weekly = pd.DataFrame({"week": week, "ours": ours, "none": none, "n": 1}).groupby("week").sum().reset_index()
    weekly = weekly[weekly["n"] >= 200]
    weekly["saved"] = 1 - weekly["ours"] / weekly["none"]
    st.subheader("Share of losses avoided each week")
    line = alt.Chart(weekly).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=BLUE))
    st.altair_chart(line.encode(
        x=alt.X("week:O", title="Weeks into the test period", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("saved:Q", title="Saved vs. approving everything", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("week:O", title="Week"), alt.Tooltip("saved:Q", title="Saved", format=".1%"),
                 alt.Tooltip("n:Q", title="Payments", format=",")]), width="stretch", height=260)
    st.subheader("Which facts have changed since training?")
    alerts = int(drift["alert"].sum())
    st.write(f"**{alerts} of {len(drift)} facts moved a lot** (PSI above 0.2, a common rule of thumb)."
             if alerts else f"None of the {len(drift)} facts moved a lot (PSI above 0.2).")
    st.dataframe(drift.head(10).assign(
        feature=lambda t: t["feature"].map(lambda f: NAMES.get(f, f)), psi=lambda t: t["psi"].round(3),
        alert=lambda t: np.where(t["alert"], "Check this", "Steady")).rename(
        columns={"feature": "Fact", "psi": "PSI", "alert": "Status"}), hide_index=True)
    st.caption("Drift is a reason to look, not proof the model is worse. Counts that only grow, such as "
               "days since a card was first seen, will drift on their own.")
