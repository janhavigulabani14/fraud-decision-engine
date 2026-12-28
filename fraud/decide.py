"""Turn a fraud probability into approve, review or decline, using dollars."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

APPROVE, REVIEW, DECLINE = 0, 1, 2
ACTIONS = ["approve", "review", "decline"]


@dataclass(frozen=True)
class Costs:
    """ASSUMPTIONS, not facts from the data. Change them to fit a business."""
    chargeback_fee: float = 25.0    # paid on top of the lost amount
    margin: float = 0.10            # profit lost when a good customer is declined
    annoyance: float = 15.0         # future business lost by declining a good customer
    review: float = 4.0             # a person's time to check one payment
    review_catch: float = 0.85      # share of fraud the reviewer spots
    review_share: float = 0.02      # reviewers can check about this share of payments


def expected_costs(p, amount, costs: Costs) -> np.ndarray:
    """What each action would cost on average. One column per action."""
    p, amount = np.asarray(p, float), np.asarray(amount, float)
    fraud_loss = amount + costs.chargeback_fee
    approve = p * fraud_loss
    review = costs.review + (1 - costs.review_catch) * p * fraud_loss
    decline = (1 - p) * (costs.margin * amount + costs.annoyance)
    return np.column_stack([approve, review, decline])


def actual_costs(is_fraud, amount, costs: Costs) -> np.ndarray:
    """The same table once we know the truth. Review still uses its average."""
    return expected_costs(np.asarray(is_fraud, float), amount, costs)


def review_bar(p, amount, costs: Costs) -> float:
    """Smallest expected saving that earns a review, given limited reviewers.

    Set once on validation. Ranking a whole test day and taking the best would
    use payments that had not happened yet.
    """
    table = expected_costs(p, amount, costs)
    saving = np.minimum(table[:, APPROVE], table[:, DECLINE]) - table[:, REVIEW]
    return max(0.0, float(np.quantile(saving, 1 - costs.review_share)))


def decide(p, amount, costs: Costs, bar: float = np.inf) -> np.ndarray:
    """Pick the cheapest action for each payment."""
    table = expected_costs(p, amount, costs)
    action = np.where(table[:, DECLINE] < table[:, APPROVE], DECLINE, APPROVE)
    saving = np.minimum(table[:, APPROVE], table[:, DECLINE]) - table[:, REVIEW]
    return np.where(saving > bar, REVIEW, action)


def best_cutoff(p, amount, is_fraud, costs: Costs) -> float:
    """The single "decline above this" score that would have cost least."""
    p = np.asarray(p, float)
    truth = actual_costs(is_fraud, amount, costs)
    order = np.argsort(-p, kind="stable")
    extra = np.cumsum((truth[:, DECLINE] - truth[:, APPROVE])[order])
    ranked = p[order]
    last_of_tie = np.r_[ranked[1:] != ranked[:-1], True]    # tied scores move together
    extra = np.where(last_of_tie, extra, np.inf)
    i = int(np.argmin(extra))
    if extra[i] >= 0:
        return np.inf                                       # declining never pays
    return float(ranked[i])


def total(action, is_fraud, amount, costs: Costs) -> np.ndarray:
    """Cost of each payment under the chosen actions."""
    return actual_costs(is_fraud, amount, costs)[np.arange(len(action)), action]


def savings_range(cost, reference, day, rounds: int = 1_000, seed: int = 7):
    """95% range for the share of cost saved, resampling whole days.

    Payments on one day are related, so resampling single payments would make
    the range look too narrow.
    """
    _, index = np.unique(np.asarray(day), return_inverse=True)
    a, b = np.bincount(index, cost), np.bincount(index, reference)
    pick = np.random.default_rng(seed).integers(0, len(a), (rounds, len(a)))
    saved = 1 - a[pick].sum(axis=1) / b[pick].sum(axis=1)
    return tuple(float(x) for x in np.quantile(saved, [0.025, 0.975]))
