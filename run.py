"""Command line: python run.py train [--sample] | stress | report

train    train the models, price every decision and save the results
         --sample uses made-up data, so you can try it without a download
         --with-v also uses the 339 unexplained V columns
stress   change each cost assumption and see if the result survives
report   copy the saved real-data results into README.md
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud.data import DAY, load, make_sample, time_split
from fraud.decide import (APPROVE, DECLINE, REVIEW, Costs, best_cutoff, decide, review_bar,
                          savings_range, total)
from fraud.drift import drift_table
from fraud.features import add_history, feature_columns
from fraud.model import MODELS


def caught_at(p, amount, is_fraud, share: float = 0.02) -> float:
    """Share of fraud dollars stopped when declining the riskiest 2%.

    Ties are broken at random, so rules with few distinct scores get a fair try.
    """
    shuffle = np.random.default_rng(7).random(len(p))
    worst = np.lexsort((shuffle, -p))[: int(len(p) * share)]
    lost = amount * is_fraud
    return float(lost[worst].sum() / lost.sum())


def quality(p, frame) -> dict:
    y, amount = frame["isFraud"].to_numpy(), frame["TransactionAmt"].to_numpy(float)
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "fraud_dollars_caught_at_2pct": caught_at(p, amount, y)}


def summarize(action, frame, costs: Costs) -> dict:
    y, amount = frame["isFraud"].to_numpy(), frame["TransactionAmt"].to_numpy(float)
    day = frame["TransactionDT"].to_numpy() // DAY
    cost = total(action, y, amount, costs)
    nothing = total(np.zeros(len(y), int), y, amount, costs)
    stopped = np.where(action == DECLINE, 1.0, np.where(action == REVIEW, costs.review_catch, 0.0))
    return {
        "cost_per_1000": float(cost.mean() * 1000), "saved": float(1 - cost.sum() / nothing.sum()),
        "saved_range": savings_range(cost, nothing, day),
        "fraud_dollars_stopped": float((stopped * amount * y).sum() / (amount * y).sum()),
        "good_declined": float((action[y == 0] == DECLINE).mean()),
        "reviewed": float((action == REVIEW).mean()),
    }


def policies(scores_val, scores_test, val, test, costs: Costs):
    """Every policy is set on validation, then applied unchanged to the test."""
    y, amount = val["isFraud"].to_numpy(), val["TransactionAmt"].to_numpy(float)
    amount_test = test["TransactionAmt"].to_numpy(float)
    out = {"approve everything": (np.zeros(len(val), int), np.zeros(len(test), int))}
    for name in MODELS:
        cut = best_cutoff(scores_val[name], amount, y, costs)
        out[f"{name}, one cutoff"] = tuple(
            np.where(s >= cut, DECLINE, APPROVE) for s in (scores_val[name], scores_test[name]))
    pv, pt = scores_val["boosted trees"], scores_test["boosted trees"]
    out["boosted trees, priced per payment"] = (
        decide(pv, amount, costs), decide(pt, amount_test, costs))
    # Give the rules the same reviewers. Otherwise the model would get credit
    # for work that people did.
    rv, rt = scores_val["simple rules"], scores_test["simple rules"]
    rules_bar = review_bar(rv, amount, costs)
    out["simple rules, priced + review"] = (
        decide(rv, amount, costs, rules_bar), decide(rt, amount_test, costs, rules_bar))
    bar = review_bar(pv, amount, costs)
    out["boosted trees, priced + review"] = (
        decide(pv, amount, costs, bar), decide(pt, amount_test, costs, bar))
    return out, bar


def by_week(p, action, frame, costs) -> list[dict]:
    y, amount = frame["isFraud"].to_numpy(), frame["TransactionAmt"].to_numpy(float)
    week = (frame["TransactionDT"].to_numpy() - frame["TransactionDT"].min()) // (7 * DAY)
    cost, nothing = total(action, y, amount, costs), total(np.zeros(len(y), int), y, amount, costs)
    rows = []
    for w in np.unique(week):
        m = week == w
        if m.sum() < 200 or y[m].sum() < 10:
            continue                            # too few to say anything
        rows.append({"week": int(w) + 1, "payments": int(m.sum()), "fraud_rate": float(y[m].mean()),
                     "pr_auc": float(average_precision_score(y[m], p[m])),
                     "saved": float(1 - cost[m].sum() / nothing[m].sum())})
    return rows


def train(args) -> dict:
    out = args.out / "sample" if args.sample else args.out
    costs = Costs()
    print("Loading..." if not args.sample else "Making practice data (made up, not real fraud)...")
    frame = add_history(make_sample() if args.sample else load(args.raw, args.with_v))
    old, val, test = time_split(frame)
    print(f"train {len(old):,} | validation {len(val):,} | test {len(test):,} | "
          f"fraud in test {test['isFraud'].mean():.1%}")
    models, scores_val, scores_test = {}, {}, {}
    for name, make in MODELS.items():
        started = time.time()
        models[name] = make().fit(old).calibrate(val)
        scores_val[name], scores_test[name] = models[name].predict(val), models[name].predict(test)
        print(f"{name}: done in {time.time() - started:.0f}s")

    actions, bar = policies(scores_val, scores_test, val, test, costs)
    val_cost = {name: summarize(a[0], val, costs)["cost_per_1000"] for name, a in actions.items()}
    best = min(val_cost, key=val_cost.get)
    p = scores_test["boosted trees"]
    y, amount = test["isFraud"].to_numpy(), test["TransactionAmt"].to_numpy(float)
    ours = total(actions[best][1], y, amount, costs)
    rules = total(actions["simple rules, priced + review"][1], y, amount, costs)
    drift = drift_table(old, test, sum(feature_columns(frame), []))
    results = {
        "data": "MADE-UP SAMPLE" if args.sample else "IEEE-CIS Fraud Detection",
        "with_v": args.with_v, "costs": asdict(costs), "review_bar": bar,
        "rows": {"train": len(old), "validation": len(val), "test": len(test)},
        "test_days": int(test["TransactionDT"].max() // DAY - test["TransactionDT"].min() // DAY + 1),
        "test_fraud_rate": float(y.mean()), "average_score_on_test": float(p.mean()),
        "best_on_validation": best,
        "saved_vs_rules": float(1 - ours.sum() / rules.sum()),
        "saved_vs_rules_range": savings_range(ours, rules, test["TransactionDT"].to_numpy() // DAY),
        "models": {name: quality(scores_test[name], test) for name in MODELS},
        "policies": {name: summarize(a[1], test, costs) for name, a in actions.items()},
        "weeks": by_week(p, actions[best][1], test, costs),
        "drift_alerts": int(drift["alert"].sum()),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "stress.json").unlink(missing_ok=True)    # it described the previous model
    (out / "results.json").write_text(json.dumps(results, indent=2))
    drift.to_csv(out / "drift.csv", index=False)
    joblib.dump({"model": models["boosted trees"], "rules": models["simple rules"],
                 "validation": val.assign(p=scores_val["boosted trees"], rules_p=scores_val["simple rules"])[
                     ["isFraud", "TransactionAmt", "TransactionDT", "p", "rules_p"]],
                 "test": test.assign(p=p, rules_p=scores_test["simple rules"])}, out / "bundle.joblib", compress=3)
    guessed = models["guessed rules"]
    lines = [f"Fraud rate in training: {old['isFraud'].mean():.1%}", "", "GUESSED RULES: fraud rate when each one fires"]
    lines += [f"  {rate:6.1%}  {name}" for name, rate in guessed.worth.items()]
    text = "\n".join(lines + ["", "SIMPLE RULES FOUND IN THE DATA (weights = [good, fraud])",
                              models["simple rules"].describe()])
    (out / "rules.txt").write_text(text)
    print("\n" + "\n".join(lines))
    print("\n" + markdown(results))
    print(f"\nSaved to {out}/")
    if args.sample:
        print("These numbers come from MADE-UP data. Never quote them.")
    return results


def markdown(r: dict) -> str:
    pct = lambda v: f"{v:.1%}"
    low, high = r["saved_vs_rules_range"]
    lines = [
        f"**On {r['rows']['test']:,} newer payments, the best policy cost {pct(r['saved_vs_rules'])} less "
        f"than simple rules with the same review team** (95% range {pct(low)} to {pct(high)}), under the cost assumptions below. "
        f"Policy chosen on validation: {r['best_on_validation']}.", "",
        "| Policy | Cost per 1,000 payments | Saved vs. approving everything (95% range) | Fraud dollars stopped "
        "| Good customers declined | Sent to review |", "| --- | --- | --- | --- | --- | --- |"]
    for name, v in r["policies"].items():
        a, b = v["saved_range"]
        saved = "" if name == "approve everything" else f"{pct(v['saved'])} ({pct(a)} to {pct(b)})"
        lines.append(f"| {name} | ${v['cost_per_1000']:,.0f} | {saved} | {pct(v['fraud_dollars_stopped'])} "
                     f"| {v['good_declined']:.2%} | {pct(v['reviewed'])} |")
    lines += ["", "| Model | PR-AUC | ROC-AUC | Fraud dollars caught by declining the riskiest 2% |",
              "| --- | --- | --- | --- |"]
    lines += [f"| {n} | {v['pr_auc']:.3f} | {v['roc_auc']:.3f} | {pct(v['fraud_dollars_caught_at_2pct'])} |"
              for n, v in r["models"].items()]
    lines += ["", f"Guessing at random would score a PR-AUC of {r['test_fraud_rate']:.3f}. "
              f"The model expected {pct(r['average_score_on_test'])} fraud in the test period and "
              f"{pct(r['test_fraud_rate'])} was fraud. "
              f"{r['drift_alerts']} features raised a drift alert."]
    return "\n".join(lines)


STRESS = [
    ("Reviewers catch 60% of fraud, not 85%", {"review_catch": 0.60}),
    ("Reviewers catch 95%", {"review_catch": 0.95}),
    ("A review costs $10, not $4", {"review": 10.0}),
    ("Half as many reviewers (1%)", {"review_share": 0.01}),
    ("No reviewers at all", {"review_share": 0.0}),
    ("No chargeback fee, not $25", {"chargeback_fee": 0.0}),
    ("Chargeback fee is $50", {"chargeback_fee": 50.0}),
    ("Profit margin is 5%, not 10%", {"margin": 0.05}),
    ("Profit margin is 30%", {"margin": 0.30}),
    ("Upsetting a good customer costs $5, not $15", {"annoyance": 5.0}),
    ("Upsetting a good customer costs $50", {"annoyance": 50.0}),
]


def stress(args) -> list[dict]:
    """Price everything again under different costs. The models do not change.

    The model and the rules both get to adapt to each new set of costs.
    """
    out = args.out / "sample" if args.sample else args.out
    if not (out / "bundle.joblib").exists():
        raise SystemExit("Train first: python run.py train")
    bundle = joblib.load(out / "bundle.joblib")
    val, test = bundle["validation"], bundle["test"]
    y, day = test["isFraud"].to_numpy(), test["TransactionDT"].to_numpy() // DAY
    amount, amount_val = (f["TransactionAmt"].to_numpy(float) for f in (test, val))
    rows = []
    for name, change in [("Costs used above", {}), *STRESS]:
        costs = replace(Costs(), **change)
        spent = {}
        for who in ("p", "rules_p"):
            bar = review_bar(val[who], amount_val, costs) if costs.review_share else np.inf
            spent[who] = total(decide(test[who], amount, costs, bar), y, amount, costs)
        rows.append({"name": name, "model": float(spent["p"].mean() * 1000),
                     "rules": float(spent["rules_p"].mean() * 1000),
                     "saved": float(1 - spent["p"].sum() / spent["rules_p"].sum()),
                     "range": savings_range(spent["p"], spent["rules_p"], day)})
    (out / "stress.json").write_text(json.dumps(rows, indent=2))
    print(stress_markdown(rows))
    if args.sample:
        print("\nThese numbers come from MADE-UP data. Never quote them.")
    return rows


def stress_markdown(rows: list[dict]) -> str:
    changed = rows[1:]
    low, high = min(r["saved"] for r in changed), max(r["saved"] for r in changed)
    lines = ["**What if my cost assumptions are wrong?** I changed one at a time. The model's saving over "
             f"simple rules ranged from {low:.1%} to {high:.1%}.", "",
             "| Assumption | Rules, cost per 1,000 | Model, cost per 1,000 | Saved (95% range) |",
             "| --- | --- | --- | --- |"]
    lines += [f"| {r['name']} | ${r['rules']:,.0f} | ${r['model']:,.0f} | {r['saved']:.1%} "
              f"({r['range'][0]:.1%} to {r['range'][1]:.1%}) |" for r in rows]
    return "\n".join(lines)


def report(args) -> None:
    path = args.out / "results.json"
    if not path.exists():
        raise SystemExit("No real results yet. Run `python run.py train` first.")
    results = json.loads(path.read_text())
    body = markdown(results)
    if (args.out / "stress.json").exists():
        body += "\n\n" + stress_markdown(json.loads((args.out / "stress.json").read_text()))
    text = args.readme.read_text()
    begin, end = "<!-- results -->", "<!-- /results -->"
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    args.readme.write_text(f"{head}{begin}\n{body}\n{end}{tail}")
    print(f"Updated {args.readme}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "stress", "report"])
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--with-v", action="store_true")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args(argv)
    return {"train": train, "stress": stress, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
