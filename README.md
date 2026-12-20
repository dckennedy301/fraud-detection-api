# Fraud Detection API

[![CI](https://github.com/dckennedy301/fraud-detection-api/actions/workflows/ci.yml/badge.svg)](https://github.com/dckennedy301/fraud-detection-api/actions/workflows/ci.yml)

A real-time fraud model for mobile-money payments, served as an API, with a
feature store, explained decisions, a live replay demo, production monitoring and a
champion vs challenger review before every model change.

**Live demo:** [fraud.dckennedy.co.za](https://fraud.dckennedy.co.za) ·
**Model health:** [fraud.dckennedy.co.za/monitoring.html](https://fraud.dckennedy.co.za/monitoring.html)

## The problem

A payment provider sees thousands of transfers an hour. A tiny share (0.16% here) are
fraud: an account is taken over, its balance is sent to a "mule" account and cashed
out. A fraud team can review only so many payments a day, so the model's job is not
"fraud or not" but **putting the right payments in front of a limited team**, and
blocking outright only the ones it is very sure about.

Every payment gets one of three decisions:

| Decision | When | Share of payments (test days) |
|---|---|---|
| **Allow** | score below the review line | 99.6% |
| **Review** | score in the top 0.5%: the fraud team's daily budget | 0.35% |
| **Block** | score ≥ 0.40, where at least 90% of payments were fraud on validation days | 0.07% |

## Results

Test days 14–16 (524,875 transfers and cash-outs, 822 fraud), never used for training
or for choosing thresholds:

| | XGBoost (this API) | Logistic regression | Largest amounts first |
|---|---|---|---|
| Precision-recall AUC | **0.542** | 0.112 | 0.024 |
| Fraud cases caught at a 0.5% review budget | **63%** | 24% | 14% |
| Stolen value caught at that budget | **92%** | 44% | 64% |

With the review line set on validation days, the live model flags 0.42% of payments
(about 740 a day), catches **61% of fraud cases and 92% of the money**, and 23% of
its alerts are fraud. Its blocks are 95% fraud and stop 44% of all fraud without a
person in the loop. Normal customers see 3.3 false alerts per 1,000 payments.

![Fraud caught for a given review workload](docs/img/budget.png)
![Precision-recall curves](docs/img/precision-recall.png)

Accuracy is not reported: a model that allows everything is 99.84% accurate.

## The data, and what had to be left out

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) (Lopez-Rojas, Elmir and
Axelsson, 2016) simulates a month of an African mobile-money service from real
logs: 6.4 million payments, of which 8,213 fraud. Only transfers and cash-outs ever
contain fraud, so the model scores those and allows the rest.

The dataset is well known for being "solved" at 99.9% AUC. That result comes from a
leak, and a large part of this project was finding and removing such artefacts:

1. **Sender balances leak the label.** In 97.8% of fraud the amount equals the
   sender's whole balance; in normal payments, 0.0%. The simulator also never shows a
   fraud from an account with a zero balance. A real system would see the balance, but
   PaySim's balances are generated from the fraud label, so a model trained on them
   learns the simulator, not fraud. Both sender-balance columns are excluded. The
   leakage audit, run on every training, shows what they would add:

   | | ROC AUC | PR-AUC | Fraud caught at budget |
   |---|---|---|---|
   | With sender balances (leaky) | 0.9996 | 0.903 | 96.8% |
   | Without (this model) | 0.943 | 0.542 | 62.8% |

2. **After day 16, normal traffic falls by 95% while fraud continues**, so fraud's
   share jumps from 0.16% to over 10%. Only days 0–16 are used.
3. **Days 2–4 are anomalous** (on day 2, 310 of 429 transfers and cash-outs are
   fraud) and are excluded. **Day 0** is a warm-up in which every recipient looks new,
   so it is only used to build recipient history.
4. **Normal customers sleep, fraud does not.** Between 01:00 and 06:00 almost every
   transfer is fraud. This is a trait of the simulator, stronger than anything real
   traffic would show, and it makes the hour one of the strongest inputs. It is kept,
   and stated here and on the demo page, rather than hidden.

![Fraud by hour of day](docs/img/by-hour.png)

### Splitting by time

Fraud models are used on tomorrow's payments, so they are tested on later days, never
on a random sample of the same days:

| Train | Validation (early stopping, thresholds) | Test |
|---|---|---|
| Days 1, 5–10 (1.3M payments) | Days 11–13 (511k) | Days 14–16 (525k) |

## Features and the feature store

| Input | Source |
|---|---|
| Transaction type, amount, hour of day | the payment |
| Recipient: new?, payments and total received before, transfers received, hours since last payment, balance | the **feature store** |

Recipient history is built **point-in-time**: a payment only sees what happened in
earlier hours, never in its own hour or later, so training matches what the API can
know when it scores. At serving time the API looks the recipient up in
`recipients.db`, a read-only SQLite snapshot of 535,766 accounts (18.6 MB) built by
the same code as the training features. A test checks that the store gives the same
features as training for the same payments.

Mule accounts tend to be new, empty and fed by many victims, so these inputs lift
PR-AUC from 0.435 (payment only) to 0.542.

## Explanations

Each decision comes with its top reasons, from XGBoost's SHAP contributions (one
`pred_contribs` call gives both the score and the reasons, in about 4 ms):

A new, empty recipient receiving 850,000 at 03:00:

```json
{
  "fraud_score": 0.9439,
  "decision": "block",
  "reasons": [
    {"description": "Hour of the day", "display": "03:00", "impact": 6.858},
    {"description": "Recipient's balance before this payment", "display": "0", "impact": 1.773},
    {"description": "Transaction amount", "display": "850.0k", "impact": 0.45}
  ],
  "recipient_history": {"known": false, "payments_received": 0, "amount_received": 0.0},
  "model_version": "20261220-103136"
}
```

Impacts are in log-odds; reasons with an impact under 0.05 are left out.

## The demo

The [demo page](https://fraud.dckennedy.co.za) replays the three test days hour by
hour through the live model: payments stream past, alerts drop into a review queue
with their reasons, and counters show fraud caught, money saved, false alerts and the
fraud that got through. Daytime hours are humbling: the model raises many false
alerts there, because daytime fraud looks like normal traffic.

## Monitoring

The [Model health page](https://fraud.dckennedy.co.za/monitoring.html) watches the
model in production. A second container plays a payment provider's traffic: about
3,000 payments a day drawn from the test days, following a 120-day cycle with a
**fraud campaign** in it, during which fraud moves to business hours and mid-sized
amounts, where the model is weakest. Three signals, the worst of which sets the page's
status:

| Signal | Measures | Amber | Red |
|---|---|---|---|
| **Alert load** | alerts this week vs the rate at sign-off | 1.25× | 2× |
| **Detection** | share of confirmed fraud caught, rolling week, outcomes known after 3 days | 10 points below sign-off | 20 points below |
| **Drift (PSI)** | score and each input, this week vs the validation days | 0.10 | 0.25 |

At the campaign's peak alerts reach 2.9× the budget and only 30% of fraud is caught
(61% at sign-off), **while the score PSI stays at 0.02, "stable"**. Fraud is a small
share of traffic, so even a large campaign barely moves the overall distribution: a
drift-only dashboard, the usual default, would have stayed green.

## Model review: champion vs challenger

A new model only goes live if it beats the current one on the same test days:

| Check | Rule |
|---|---|
| Ranking power | PR-AUC no more than 0.01 below the champion |
| Fraud cases caught | no more than 2 points below |
| Stolen value caught | no more than 2 points below |
| Alerts within the team's budget | at most 1.2× the 0.5% budget |
| Blocked payments are fraud | at least 85% |
| Scoring speed | 95th percentile under 25 ms per payment |

The first champion used only the payment itself (3 inputs). The challenger added the
recipient history and won on quality, but **failed the speed check at 36.7 ms**:
building a pandas frame per request and computing reasons row by row. Scoring from a
float32 NumPy array with `inplace_predict`, and taking score and reasons from one
`pred_contribs` call, brought it to about 4 ms with identical scores (within 5e-7). It
then passed all six checks and was promoted; the old model is archived.

## API

| Endpoint | |
|---|---|
| `POST /score` | score one payment: decision, score, reasons |
| `GET /replay?hour=0..71` | one hour of the test days, scored, for the demo |
| `GET /model-info` | version, thresholds, test metrics |
| `GET /monitoring.json` | the Model health data |
| `GET /health` | liveness |

```bash
curl -X POST https://srv-diag.tailfab441.ts.net:8443/score \
  -H 'Content-Type: application/json' \
  -d '{"type":"TRANSFER","amount":850000,"step":340,"recipient":"C1234567890","recipient_balance":0}'
```

Payment types other than transfers and cash-outs are allowed with a score of 0. `/score`
is limited to 60 requests a minute per visitor.

## Run it

```bash
make install
# Download PaySim from Kaggle (ealaxi/paysim1) and unzip it into data/raw/
make data            # point-in-time features and the recipient snapshot (about 1 min)
make train-basic     # first champion: payment only
make challenger      # recipient history
make review promote  # six checks, then promote
make charts          # README images
make serve           # http://127.0.0.1:8000
make test            # 41 tests; they use generated data, no download needed
```

Experiments are tracked in MLflow (`make mlflow`). Without the Kaggle data,
`make train-synthetic` trains on generated payments of the same shape (as CI does).
Deployment (Docker, Tailscale Funnel, static pages) is in [DEPLOY.md](DEPLOY.md).

![Training curve](docs/img/training-curve.png)

## Project layout

```
src/fraud_detection/
  data.py        PaySim loading, exclusions, point-in-time recipient history
  features.py    model inputs
  store.py       read-only SQLite feature store
  train.py       time split, XGBoost, thresholds, baselines, leakage audit, report
  model.py       scoring, decisions, SHAP reasons
  compare.py     champion vs challenger review and promotion
  monitoring.py  score log, PSI, alert load, detection, dashboard data
  simulate.py    daily traffic with a fraud campaign
  api.py         FastAPI app
  static/        demo and Model health pages
```

## Data licence

PaySim: E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money
simulator for fraud detection", 28th European Modeling and Simulation Symposium, 2016.
Dataset on [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The data is not
included in this repository; the trained model and recipient snapshot derived from it
are not published here either.
