# Synthetic training and validation

Run from the repository root with Python 3.11. Install the hashed dependency lock
using `python -m pip install --require-hashes -r requirements.lock`. The lock
includes Windows and Linux dependencies, and CI runs on both platforms. To refresh the lock, run
`uv pip compile requirements.txt --universal --python-version 3.11 --generate-hashes -o requirements.lock`
and repeat the CI commands.

`python -m engine.train` generates seeded fictional events and writes
`artifacts/synthetic.sqlite`, four stage models, a matched post-call baseline, and
`artifacts/evaluation.json`. Run training with a single writer in the local demo.
Restart the API after training to reload its cached models.
`python -m pytest -q` runs the automated suite.

## Local event contract

`engine.cohorts` owns version 1 of the SQLite schema. Submit a batch of events
using `append_events`. Events have merchant-scoped event and entity IDs,
a stage, a kind, and timezone-aware occurrence and ingestion timestamps.
Use pseudonymous shipment IDs for checkout, NDR, and post-call. Use
pseudonymous order-item IDs for delivered items. A duplicate merchant and
event ID rejects the batch. Corrections use new event IDs and retain their
actual ingestion time.

| Stage | Feature snapshot | Label |
| --- | --- | --- |
| Checkout | Checkout fields | Shared terminal shipment outcome |
| NDR | Checkout fields and NDR context | Shared terminal shipment outcome |
| Post-call | NDR fields and structured conversation evidence | Shared terminal shipment outcome |
| Delivered item | Checkout fields and effective return-window length in days | Explicit final returned or kept disposition |

Record terminal shipment outcomes at stage `checkout` for the corresponding
shipment entity. Exclude cancellations from all shipment model cohorts.
For delivered items, use delivery as the prediction timestamp and emit the
final disposition at or after the end of the item’s return window. An earlier
return-request event or an absent return event cannot establish a final label.

Each cohort uses the first prediction per merchant and entity at that stage.
The join selects the most recent stage snapshot whose occurrence and ingestion
timestamps are both at or before the prediction timestamp. It selects the
latest outcome available at the evaluation cutoff and excludes missing,
premature, or ineligible rows. The store expects the producer to compute
historical rates from information available at snapshot time. It currently
validates and joins snapshots. The synthetic generator supplies fixture rates.

## Experiment

All four stages train from point-in-time cohorts. Post-call evidence is
generated from observed NDR context and independent noise on a subset of
NDR shipments. The matched baseline fits on the same post-call rows using
only NDR fields. Delivered-item examples come from delivered synthetic
shipments and use compressed one- or two-day return windows to exercise
label maturity. The constant baseline uses fit-window return prevalence.
The final cutoff covers every generated item outcome. The first 60% of
prediction timestamps are for fitting, the next 20% for logistic calibration,
and the last 20% for evaluation. Boundaries use first prediction events
independently of whether a label eventually arrives. Fit and calibration each
query the event store as of just before the next window starts. Late outcomes
remain outside those folds, and later corrections cannot replace labels that
were available at the fold cutoff.
The report includes class prevalence, average precision, and Brier scores
before and after calibration. Scores describe the seeded generator.
Changes in these metrics cannot establish intervention impact. The report also
breaks down sample count, outcome rate, mean risk, Brier score, and feature
missingness by merchant for the calibration and test windows. These are
descriptive drift indicators. The calibration window is a fitted reference.
The report includes changes in COD share, observed outcome rate, mean risk,
Brier loss, and feature missingness. Each merchant has counts for both windows.
A missing window yields a null comparison. Production alert thresholds
require authorized data and minimum sample sizes.

Run the multi-merchant scenario separately with
`python -m engine.train --shifted-merchant --output artifacts/shifted`.
The second merchant starts with a 60% simulated COD probability and moves to
90% in its final 20% of checkout timestamps. Both merchants share the temporal
split within each stage, and the report compares each merchant separately.

`engine.return_reasons` defines a versioned multi-label post-delivery taxonomy
and offline evaluation from paired reference and predicted labels. It reports
exact match, micro-F1, and per-reason precision, recall, F1, and support.
Unknown has an explicit label. The evaluation contract is exercised with
fixtures. Sarvam extraction still uses the existing shipment conversation
schema, and multilingual extraction quality has yet to be measured.

## Recorded verification

Python 3.11.18, seed 42, synthetic events only. Two successive runs produced
identical evaluation JSON.

| Stage | Holdout rows | Average precision | Brier before | Brier after |
| --- | ---: | ---: | ---: | ---: |
| Checkout | 2,400 | 0.28284 | 0.14307 | 0.14303 |
| NDR | 669 | 0.71911 | 0.22256 | 0.22347 |

The NDR calibrator increased Brier loss on its held-out window. Keep that
comparison visible when evaluating future calibration methods. The original
checkout passed 7 tests. The updated suite passed 19 tests.

The fold cutoff change produced byte-identical seed-42 evaluation JSON against
commit `ec79d34` on Windows with Python 3.11.9. All 19 tests passed, including a
regression case with a missing outcome and a correction at the fold boundary.

The synthetic stage extension preserved both checkout and NDR stage reports
exactly. The post-call evidence candidate improved both reported metrics
against the matched baseline in this seed. Its evidence was generated from
existing NDR inputs, so that result alone cannot establish incremental value
from real conversation evidence. The delivered-item model beat the constant
baseline. Logistic calibration increased holdout Brier loss for both new
stages. The demo studio can replay post-call inference. Delivered-item
inference and the matched post-call baseline remain offline experiments.

| Stage | Holdout rows | Baseline AP | Candidate AP | Baseline Brier | Raw candidate Brier | Calibrated candidate Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Post-call | 507 | 0.73426 | 0.74604 | 0.22039 | 0.21650 | 0.21891 |
| Delivered item | 1,959 | 0.13425 | 0.20931 | 0.11648 | 0.11452 | 0.11512 |

Windows with Python 3.11.9 passed all 20 tests.

In the two-merchant checkout experiment, both merchants had 2,160 calibration
and 2,400 test rows. COD share changed by +0.05 percentage points for the
reference merchant and +28.97 points for the shifted merchant. Observed RTO
rates changed by +0.04 and +2.84 points, respectively. On the pooled NDR
holdout, Brier loss moved from 0.21970 before calibration to 0.21997 after.
The single-merchant and shifted runs exercise monitoring under synthetic conditions.

### Temporal calibration selection experiment

`temporal_calibration_selection` reports a replay of choosing raw scores or
logistic recalibration by Brier loss. The selector fits the logistic
calibrator on the earlier half of the calibration window, using only labels
known strictly before the midpoint. It compares both methods on the later
half, then evaluates the selected method on the untouched test window.
When logistic is selected, the test score uses the logistic fit on the full
calibration window. Folds lacking both classes default to raw scores for
the replay and report no validation Brier score.

| Scenario | Checkout | NDR | Post-call | Delivered item |
| --- | --- | --- | --- | --- |
| Single merchant | Raw, 0.14307 | Logistic, 0.22347 | Logistic, 0.21891 | Raw, 0.11452 |
| Shifted merchant included | Raw, 0.15549 | Logistic, 0.21997 | Raw, 0.22100 | Raw, 0.11196 |

The selector chose logistic for NDR in both scenarios even though raw
holdout Brier was lower in both (0.22256 and 0.21970). It chose raw for checkout
in both scenarios, where logistic had a slight holdout advantage. The shorter
inner delivered-item fit windows had zero matured labels. The selector
therefore remains diagnostic; saved models keep the existing calibration
behavior. These two scenarios share synthetic data, and promotion requires an
independent evaluation with longer windows. Windows with Python 3.11.9 passed
all 22 tests.

## Merchant demonstration dataset

Run `python -m engine.train --merchant-demo` to generate 18,000 fictional
checkout orders over 180 days across apparel, home goods, and accessories.
Each merchant has a fixed seed, a distinct payment mix, route pressure, and
return propensity. Product and route volumes are skewed. Payment mix and
delays vary seasonally. Outcome probabilities combine multiple signals and
noise, with overlap between positive and negative outcomes.

The generator only updates historical rates when its event clock reaches the
ingestion time of a courier outcome or a mature item disposition. Missing
history stays null. Late NDR reason updates arrive after the score snapshot,
and ambiguous reasons stay unknown. Checkout history is carried forward into
later stages. The SQLite file includes the fictional SKU and route codes
and early return requests in separate tables for inspection. The model does
not use these tables to reconstruct features or treat an early request as a
final return. Of 13,844 observed delivery predictions, 1,439 are missing a
final disposition at the cutoff and are excluded. The data contains 2,140
early return requests observed by that cutoff.

The simple baseline scores each row with the fit-window outcome rate for its
payment method. The report includes the exact fitted rates and overall and
slice-level average precision and Brier scores on later dates. Slices cover
merchant, payment method, sparse history, month, score band, and NDR reason
or return-window length where applicable. Average precision is omitted when a
slice has only one class.

| Stage | Holdout rows | Payment baseline AP | Model AP | Payment baseline Brier | Model Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkout | 3,133 | 0.24987 | 0.29595 | 0.16917 | 0.16712 |
| NDR | 1,132 | 0.50617 | 0.56108 | 0.24656 | 0.24290 |
| Post-call | 819 | 0.51400 | 0.55328 | 0.24637 | 0.24451 |
| Delivered item | 1,325 | 0.22453 | 0.26435 | 0.17061 | 0.17148 |

- The post-call candidate lost to the matched NDR-feature baseline on both
  metrics. The matched baseline scored 0.56513 AP and 0.24384 Brier. Both
  artifacts are retained for comparison.
- The delivered-item candidate ranked better than the payment baseline but
  lost on calibrated Brier. Raw Brier was 0.16982. For apparel, the calibrated
  model averaged 17.94% predicted risk against 32.07% observed returns. Keep
  the simple baseline for probability comparisons pending another validation.
- Checkout apparel Brier was 0.17121 versus 0.17086 for its payment baseline.
  For NDR, 1,103 of 1,132 scores fell between 35% and 65%. Only 12 exceeded
  65%, so performance at the high end is weakly supported.

Merchant demonstration models are written to `artifacts/merchant-demo` and
do not replace the Call Studio defaults. All scores and outcomes are synthetic.

## Public-data delivery benchmark

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
as `data/olist.zip`, then run `python -m engine.olist_benchmark data/olist.zip`.
The script reads only status and three timestamps from the orders CSV. It
records the archive checksum and aggregate metrics in
`artifacts/olist/evaluation.json`. Source data and generated results stay
outside Git.

The retrospective target is delivery after the estimated calendar date among
orders recorded as delivered within 60 days. The model uses the estimated
delivery interval and the weekday and hour of purchase. The benchmark assumes
the published estimate represents the original promise. The archive supplies
no revision or ingestion history to verify that assumption. Cancelled,
undelivered and later-than-60-day outcomes are outside this cohort.

Fit on 50,073 earlier orders with a complete 60-day observation window before
April 1, 2018. Evaluate once on 25,759 orders purchased from April through
July 2018 with complete observation by October 1. The constant baseline uses
the 5.34% late rate from the fit period. Holdout lateness was 3.84%.
Average precision rose from 0.03836 to 0.04588, and Brier loss changed from
0.037112 to 0.037094. The model averaged 5.39% predicted risk and had worse
Brier loss than the baseline in April, May and July. The small overall gain
does not justify replacing the Studio models. This benchmark provides no
direct validation of RTO, post-delivery returns or NDR interventions.

The [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
provides dated retail transactions and cancellation invoices. It lacks
delivery confirmations and verified return dispositions for this project’s
shipment and delivered-item targets.

### Fresh August holdout

Run `python -m engine.olist_benchmark data/olist.zip --challenge --output artifacts/olist/challenge.json`.
The challenge reserves 4,784 eligible orders purchased August 1–17, 2018,
with 60 days of follow-up. The updated recipes use only earlier purchases
whose observation windows were complete before August 1. The promise-only
baseline estimates the late rate by promised days and shrinks each group's
rate toward the fit prevalence with 100 pseudo-observations.

| Recipe | Average precision | Brier loss |
| --- | ---: | ---: |
| Constant updated fit prevalence | 0.07609 | 0.07032 |
| Smoothed promise days | 0.08498 | 0.07051 |
| Updated CatBoost | 0.06641 | 0.07082 |
| Recent-only CatBoost | 0.05634 | 0.07496 |
| Original CatBoost | 0.17675 | 0.06698 |

The original recipe led on both metrics. Adding later eligible training
orders hurt in this replay, as did restricting fit to recent data. Keep the
original as the public benchmark reference. The August result covers one
short period from the same marketplace. The Studio uses its existing
synthetic models.

## Public fashion item-return benchmark

The [Data Mining Cup 2016 participant write-up](https://github.com/jlyang1990/Data_Mining_Cup_2016)
describes anonymized fashion orders with returned quantities. Download the
[archived competition files](https://www.kaggle.com/datasets/oscarm524/predicting-returns-of-discounted-articles-sales)
to `data/dmc2016.zip` and run
`python -m engine.fashion_benchmark data/dmc2016.zip`.

The target is whether at least one unit on a purchased line was returned.
The experiment fits on purchases before April 2015, leaves April through
June unused, and tests on July through September 2015 from the labeled
historical file. The archive does not record when return labels became
available. The three-month gap reduces that concern but cannot verify
point-in-time label maturity. This is a retrospective checkout benchmark.

The constant and smoothed product-group baselines use fit labels only.
CatBoost uses checkout-side line attributes. Its basket variant also uses
the quantity across the order and the distinct sizes for the same article
and color in that order. The benchmark calculates those features before any
return-label filtering. It uses anonymous order and article keys only to
group rows. Customer IDs are never read. It writes aggregate metrics and
the archive checksum under `artifacts/fashion`. The archive and artifacts
stay outside Git.

On Windows with Python 3.11.9, the fit set contained 1,539,947 lines. The
holdout contained 361,862 lines, with a 52.06% observed return rate.

| Recipe | Average precision | Brier loss |
| --- | ---: | ---: |
| Constant fit prevalence | 0.52064 | 0.24960 |
| Smoothed product-group rate | 0.58035 | 0.24366 |
| Line-only CatBoost | 0.62457 | 0.23614 |
| Basket CatBoost | 0.69493 | 0.22124 |

Basket features improved both metrics in all three months. Keep the basket
recipe as the research reference for this dataset. Its performance reflects
one historical fashion retailer and a high-return cohort. The benchmark does
not measure return prevention, shipment RTO, or cross-merchant performance.
The test suite passed 27 tests.

### Separate competition holdout

Run `python -m engine.fashion_benchmark data/dmc2016.zip --competition-holdout`
to score the same four recipes on October–December 2015 orders. This uses
the same pre-April fit window and model settings as the historical benchmark.
The competition order and label files are joined on order, article, color,
and size codes with a one-to-one cardinality check. Incomplete keys, missing
matches, and impossible return quantities fail the run. All 341,098 released
labels matched before filtering out lines with zero ordered quantity.
The July–September report stays separate from `artifacts/fashion/competition.json`.

The scored cohort contained 334,406 lines with a 54.17% observed return rate.

| Recipe | Average precision | Brier loss |
| --- | ---: | ---: |
| Constant fit prevalence | 0.54172 | 0.24851 |
| Smoothed product-group rate | 0.59171 | 0.24435 |
| Line-only CatBoost | 0.63844 | 0.23576 |
| Basket CatBoost | 0.70523 | 0.22135 |

The basket recipe led on both metrics every month. Its mean prediction was
52.70%, below the observed 54.17%. This confirms the ranking and Brier
improvement in a later period from the same retailer. A different merchant
and verified label availability remain necessary to assess portability and
point-in-time readiness. All 28 tests passed.

### New-article and basket-size diagnostics

Both reports now break out results by whether an article appears in the fit
cohort and whether the same article and color was ordered in multiple sizes.
The slices are disjoint. Rows with missing article or size information are
reported separately when present. Article identifiers are used to check fit
membership and assemble basket features. They are excluded from model inputs.
The diagnostic reuses the existing holdouts and model settings.

On the competition holdout, 95.2% of lines belonged to articles outside the
fit cohort. The basket model improved both metrics in all four slices.

| Article and size combination | Lines | Item-only AP | Basket AP | Item-only Brier | Basket Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seen article, one size | 14,981 | 0.5428 | 0.5660 | 0.1962 | 0.1897 |
| Seen article, multiple sizes | 989 | 0.7410 | 0.7549 | 0.2779 | 0.2198 |
| New article, one size | 275,075 | 0.6049 | 0.6600 | 0.2403 | 0.2294 |
| New article, multiple sizes | 43,361 | 0.7952 | 0.8105 | 0.2197 | 0.1813 |

The largest slice, new articles ordered in one size, averaged 50.04%
predicted risk versus 52.05% observed. The smaller seen-article,
multiple-size slice averaged 64.85% predicted versus 61.17% observed.
These gaps describe group averages and do not quantify individual uncertainty.
All 29 tests passed.

## Local India order-line benchmark

Run `python -m engine.india_returns_benchmark data/india_ecommerce_orders_returns.csv --observed-through 2026-09-30`.
The [Kaggle publisher](https://www.kaggle.com/datasets/abirambharathisa/india-e-commerce-orders-and-returns-2024-2026)
describes the marketplace and records as synthetic and releases them under
CC0. This benchmark measures behavior on the generated dataset. Complete
observation through September 30 remains an evaluation assumption.

The target is a recorded request within ten calendar days of delivery, including
requests later rejected. Cancelled and RTO items are outside this cohort.
Fitting uses 104,599 delivered items whose ten-day windows ended before
January 1, 2026. The holdout contains 45,993 items ordered from January 1
onward with an assumed complete ten-day window. Both models are scored on
this delivered cohort. The delivery variant adds elapsed delivery time to
the checkout fields. The evaluation uses no customer IDs, demographics,
post-delivery reviews, refund data or final status as model features.

| Recipe | Average precision | Brier loss |
| --- | ---: | ---: |
| Constant fit prevalence | 0.12578 | 0.11009 |
| Smoothed category baseline | 0.21460 | 0.10380 |
| Checkout fields | 0.25821 | 0.10237 |
| Delivery fields | 0.26479 | 0.10203 |

The delivery-field model averaged 12.99% predicted versus 12.58% observed.
The CSV has final RTO status but lacks failed-attempt timestamps, so this
benchmark does not validate the Studio's failed-delivery workflow.
The aggregate report is written to `artifacts/india-returns/evaluation.json`.
The source CSV and generated report stay outside Git. All 30 tests passed.
