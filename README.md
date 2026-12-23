# How far do evaluation shortcuts overstate a fab yield model?

A model that predicts failing product from process sensors is only useful on product made after it was
trained. Many evaluations split the data at random instead, or pick sensors before splitting. This
project measures what each shortcut adds to the score.

It uses SECOM: 1,567 products from a real semiconductor process, 590 anonymous sensor readings each,
and 104 failures in the in-house line test.

## What was found

| Shortcut | Honest AUROC | Shortcut AUROC | Evidence |
| --- | ---: | ---: | --- |
| Ignore time order (logistic regression) | 0.590 | 0.646 | p = 0.004, 500 shuffles |
| Ignore time order (random forest) | 0.536 | 0.702 | p = 0.005, 200 shuffles |
| Choose 40 sensors on all data, then cross-validate | 0.689 | 0.772 | higher in 20 of 20 repeats |

- With random order, the random forest looks better than logistic regression. In time order it is
  worse, and close to guessing.
- The rules for the first and third rows were committed before any model was fitted
  ([PREREG.md](PREREG.md)). The random forest was registered as a secondary check.
- Failures cluster early: 14.9% in the first sixth of the data. A stricter control, added after seeing
  the first results, keeps that sequence and only swaps products within the same class. The gap remains
  (logistic regression p = 0.010, random forest p = 0.005).

Every number, block by block: [RESULTS.md](RESULTS.md) (in Chinese).

## Method

Products are sorted by test time and cut into six equal blocks. Each model trains on blocks 1 to k and
predicts block k + 1. The comparison repeats exactly the same procedure on shuffled product order, so
the training sizes match and only time differs.

## Reproduce

Python 3.11. No GPU; about 5 minutes on six CPU threads.

1. `pip install -r requirements.txt`
2. Download [SECOM](https://archive.ics.uci.edu/dataset/179/secom) and unpack it into `data/`.
3. `python secom.py`
4. `python -m pytest`

## Limits

- Even the honest scores are too low to use for screening product.
- The test blocks hold only 6 to 22 failures each, so single-block scores are very noisy.
- On the 10% of products ranked riskiest, logistic regression did not get worse in time order (24.1% of
  failures caught, against 21.6% shuffled). The drop is in AUROC.
- One process and three months of data. The sensors are anonymous, so nothing here explains why the
  process changed.

## Data

M. McCann and A. Johnston, SECOM, UCI Machine Learning Repository, 2008.
