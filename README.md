# Fraud decision engine

Decides whether to approve, review or decline a card payment by asking which choice is likely to cost the least money.

Most fraud projects stop at a score. A score of 20% on a $15 payment and on a $1,500 payment should not lead to the same decision, so this one prices each choice.

**[Try the live demo](https://fraud-decision-engine-janhavi.streamlit.app/)** (made-up payments, may take a minute to wake up)

<img width="2878" height="1448" alt="image" src="https://github.com/user-attachments/assets/092041e8-3ee3-4603-ac00-ebe767adb9c9" />


## Results

<!-- results -->
**On 118,108 newer payments, the best policy cost 28.3% less than simple rules with the same review team** (95% range 24.8% to 31.7%), under the cost assumptions below. Policy chosen on validation: boosted trees, priced + review.

| Policy | Cost per 1,000 payments | Saved vs. approving everything (95% range) | Fraud dollars stopped | Good customers declined | Sent to review |
| --- | --- | --- | --- | --- | --- |
| approve everything | $6,024 |  | 0.0% | 0.00% | 0.0% |
| guessed rules, one cutoff | $6,024 | 0.0% (0.0% to 0.0%) | 0.0% | 0.00% | 0.0% |
| simple rules, one cutoff | $6,190 | -2.7% (-7.3% to 1.6%) | 36.4% | 8.44% | 0.0% |
| logistic regression, one cutoff | $5,098 | 15.4% (10.7% to 19.9%) | 53.3% | 6.93% | 0.0% |
| boosted trees, one cutoff | $4,278 | 29.0% (25.3% to 32.8%) | 52.6% | 4.69% | 0.0% |
| boosted trees, priced per payment | $4,075 | 32.4% (28.9% to 35.7%) | 48.2% | 2.50% | 0.0% |
| simple rules, priced + review | $4,336 | 28.0% (24.7% to 31.5%) | 39.2% | 1.65% | 2.2% |
| boosted trees, priced + review | $3,109 | 48.4% (45.0% to 52.0%) | 59.3% | 1.86% | 2.1% |

| Model | PR-AUC | ROC-AUC | Fraud dollars caught by declining the riskiest 2% |
| --- | --- | --- | --- |
| guessed rules | 0.035 | 0.507 | 1.4% |
| simple rules | 0.126 | 0.775 | 8.0% |
| logistic regression | 0.420 | 0.858 | 22.8% |
| boosted trees | 0.477 | 0.885 | 23.4% |

Guessing at random would score a PR-AUC of 0.034. The model expected 3.6% fraud in the test period and 3.4% was fraud. 7 features raised a drift alert.

**What if my cost assumptions are wrong?** I changed one at a time. The model's saving over simple rules ranged from 22.4% to 30.2%.

| Assumption | Rules, cost per 1,000 | Model, cost per 1,000 | Saved (95% range) |
| --- | --- | --- | --- |
| Costs used above | $4,336 | $3,109 | 28.3% (24.8% to 31.7%) |
| Reviewers catch 60% of fraud, not 85% | $4,784 | $3,468 | 27.5% (24.5% to 30.2%) |
| Reviewers catch 95% | $4,150 | $2,945 | 29.0% (25.1% to 32.9%) |
| A review costs $10, not $4 | $4,465 | $3,235 | 27.6% (24.2% to 30.9%) |
| Half as many reviewers (1%) | $4,851 | $3,384 | 30.2% (26.6% to 33.4%) |
| No reviewers at all | $5,635 | $4,075 | 27.7% (23.8% to 31.0%) |
| No chargeback fee, not $25 | $3,560 | $2,653 | 25.5% (21.5% to 29.4%) |
| Chargeback fee is $50 | $5,017 | $3,525 | 29.7% (26.4% to 33.2%) |
| Profit margin is 5%, not 10% | $4,216 | $2,957 | 29.9% (25.9% to 34.1%) |
| Profit margin is 30% | $4,383 | $3,333 | 24.0% (20.4% to 27.3%) |
| Upsetting a good customer costs $5, not $15 | $4,056 | $2,899 | 28.5% (24.2% to 32.8%) |
| Upsetting a good customer costs $50 | $4,385 | $3,404 | 22.4% (18.5% to 26.0%) |
<!-- /results -->

**What I learned.** I first compared the model with fraud rules I guessed from common sense, such as an unusually long distance. On real data together they were no better than chance, so beating them proved nothing. I replaced the baseline with rules found in the training data. I made this change after seeing the first test results. It makes the comparison harder for the model, not easier.

I also tried the 339 V columns. Cost was $3,102 per 1,000 payments with them and $3,109 without, ROC-AUC was 0.881 against 0.885, and drift alerts rose from 7 to 18. I left them out, because the simpler model can be explained and costs about the same.

## How it decides

For a payment with fraud probability *p*:

| Choice | Expected cost |
| --- | --- |
| Approve | *p* × (amount + chargeback fee) |
| Decline | (1 − *p*) × (lost profit + cost of upsetting a good customer) |
| Review | reviewer's time + the fraud the reviewer misses |

Reviewers can only check about 2% of payments, so review goes to the ones where it saves the most.

**These costs are my assumptions, not facts from the data:** a $25 chargeback fee, 10% profit margin, $15 for upsetting a good customer, $4 per review, and a reviewer who spots 85% of fraud. The app has a slider for each one, because a different business would have different numbers, and the results above show what happens when they change.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run.py train --sample   # made-up data, no download needed
streamlit run app.py
```

For real results, join the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) competition on Kaggle, accept its rules, and put the download in `data/raw/`. Then:

```bash
python run.py train
python run.py stress           # does it survive other cost assumptions?
python run.py report           # copies the results into this README
```

Add `--with-v` to include the 339 unexplained V columns. It needs more memory.

## Data

About 590,000 online card payments from Vesta, of which 3.5% are fraud. This repository contains no Kaggle data and no model trained on it. The made-up sample has the same columns and is only for tests and demos.

## Design choices

- **Split by time.** Train on the oldest 60%, make every choice on the next 20%, and report results on the newest 20%.
- **No peeking.** Card history counts only earlier payments. It never uses past fraud labels, because a chargeback can arrive months later. Tests check both.
- **Probabilities must be honest.** The score is multiplied by dollars, so 30% has to mean about 30%. Scores are calibrated on validation.
- **Fair opponent.** The baseline is a dozen "if this and this" rules found in the training data, using only facts with a plain meaning. It gets the same costs and the same number of reviewers as the model.
- **Unexplained columns left out.** The V columns have no public meaning, so a reviewer could not act on them. Adding them did not help either.
- **Ranges, not single numbers.** Savings come with a 95% range from resampling whole days.
- **Finding the same card.** The data has no card ID. Combining the card code, billing region and first-use date gives a good guess, an idea from the competition's winning team.

## Limits

- The dollar results depend on the cost assumptions.
- Once a card had a reported chargeback, the data provider also marked later linked payments as fraud. Some "fraud" is therefore a known bad account returning, which is easier to catch than a first attempt.
- The review step is simulated. Real reviewers vary, and good customers may give up while waiting.
- Validation is used both to calibrate and to choose cutoffs.
- Card history starts when the data starts, so early payments look newer than they are.
