# YMS Financials Assignment

## Will a Nifty-50 stock move more than 2% today?

For every trading day and every Nifty-50 stock, predict **before the market opens** whether the stock will trade more than 2% away from its previous close at any point during the day:

```python
moved = max(high - pclose, pclose - low) / pclose > 0.02
```

Here, `high` and `low` are that day's high and low, and `pclose` is the previous close. In other words, the stock leaves the band `(pclose × 0.98, pclose × 1.02)` at least once.

**Example:** ADANIENT on 2026-03-04 had `pclose = 2124.6`, so its band was 2082.1 to 2167.1. That day, its low was about 2037.5, which is 4.10% below `pclose` (`down_move_pct = 4.0996`), while its high stayed below `pclose` (`up_move_pct = -0.9414`). The largest move was 4.10% > 2%, so `moved = True`.

**Dataset size:** 50 stocks × 138 trading days = 6,900 (date, stock) rows: 97 training days (4,850 rows, 41.2% moved) and 41 test days (2,050 rows, 34.4% moved), all between 2026-03-04 and 2026-10-30.

## Running the Solution

```bash
python prepare_user_historical_info.py --out user_historical_info.csv
python evaluator/run_evaluation.py .                          # training dates
python evaluator/run_evaluation.py . --data evaluator/data    # held-out test dates
```

Each run writes `eval_predictions/` and `eval_score.json` and prints precision, recall, score, and `PASS`/`FAIL`.

## Repository Structure

| Path | Contents |
|---|---|
| `data/historical_info/<YYYYMMDD>_n50.info.csv` | One file per **training** date (97 dates, 2026-03-04 .. 2026-10-30), 50 rows (one per stock), known at that day's open |
| `data/train_labels.csv` | The answer for every training (date, name): `moved`, plus `max_move_pct`, `up_move_pct`, `down_move_pct` |
| `data/all_dates.txt` | All 138 dates: the training dates and the 41 test dates, which are drawn at random from the same period |
| `data/n50_names.txt` | The 50 stock symbols |
| `predict.py` | Inference script called once per date |
| `model_params.json` | Learned Logistic Regression parameters, imputation medians, scaling statistics, and probability threshold |
| `prepare_user_historical_info.py` | Builds `user_historical_info.csv` |
| `user_historical_info.csv` | Pre-open supplementary features covering all 138 dates × 50 stocks |
| `NOTES.md` | Modeling approach, feature engineering, chronological validation, threshold selection, and experiment results |
| `requirements.txt` | Python package dependencies |
| `test_predictions.py` | The official scorer |
| `evaluator/run_evaluation.py` | Grades the submission one date at a time with no future data |
| `evaluator/data/` | Grading data: `info_all.csv`, `test_dates.txt`, `test_labels.csv`, `labels_all.csv`, `train_dates.txt`, `dropped_dates.txt`, `masked_train_dates.txt` |
| `evaluator/build_dataset.py` | Reference script showing how the dataset was constructed |
| `evaluator/baselines.py` | Reference scores of simple rules on the test dates |

### Columns of an info file

Everything in an info file is known before 09:15 on that date.

| Column | Meaning |
|---|---|
| `date`, `name` | Trading day (YYYYMMDD), NSE symbol |
| `pclose` | Previous trading day's close (the reference price for the 2% band) |
| `phi`, `plo` | Previous trading day's high and low (blank if that day's data is incomplete) |
| `pvolume` | Previous day's cash-market traded value, in rupees |
| `mddv_20` | Median daily traded value over the last 20 days, in rupees |
| `vix_asof` | The date the VIX columns below were computed on (the latest day before `date`) |
| `vix` | The stock's option-implied volatility (annualised %), averaged over `vix_asof`'s session |
| `vix_1m`, `vix_3m`, `vix_6m`, `vix_1y` | Averages of the daily `vix` over the last 30 / 90 / 180 / 365 calendar days up to `vix_asof` |
| `vix_zscore_smooth`, `vix_zscore_raw` | How high the stock's `vix` is compared with the typical volatility of all ~224 F&O stocks |

### Understanding the volatility columns

- **`vix`**: The volatility the options market expects for that stock over the next ~30 days, averaged over `vix_asof`'s session (annualised %). `vix / sqrt(252)` approximates one standard deviation of a daily close-to-close move.
- **`vix_1m`, `vix_3m`, `vix_6m`, `vix_1y`**: Rolling averages of daily `vix` over the last 30 / 90 / 180 / 365 calendar days.
- **`vix_zscore_smooth`**: `(vix - M) / S`, where `M` and `S` are the cross-sectional mean and spread across ~224 F&O stocks.
- **`vix_zscore_raw`**: Same calculation on the unsmoothed minute-by-minute VIX.

In `data/historical_info/`, 29 training dates have `pclose`, `phi`, `plo`, and the VIX columns blanked because the previous day was a test day. During grading, every info file provided is unmasked.

## Evaluation

Grading runs `evaluator/run_evaluation.py` on the 41 test dates, executing `predict.py` once per date in an isolated sandbox containing only:

- `historical_info/` for dates `<= D`
- `user_historical_info.csv` filtered to rows with `date <= D`

```python
precision = TP / (TP + FP)
recall    = TP / (TP + FN)

score     = sqrt(1 / (0.75 / precision + 0.25 / recall))
pass      = precision > 0.60
```

### Reference scores on the test dates

Results from `python evaluator/baselines.py`:

| Rule | Precision | Recall | Score | Result |
|---|---|---|---|---|
| Flag everything | 0.344 | 1.000 | 0.642 | Fail |
| Only the top 1% by implied daily volatility | 0.895 | 0.024 | 0.299 | Pass |
| Only the top 3% by implied daily volatility | 0.823 | 0.072 | 0.478 | Pass |
| The template `predict.py` | 0.533 | 0.439 | 0.711 | Fail |
| Implied daily volatility, tuned to 60% precision on train | 0.515 | 0.472 | 0.710 | Fail |
| Implied daily volatility, tuned to 70% precision on train | 0.617 | 0.242 | 0.667 | Pass |
| VIX z-score, tuned to 70% precision on train | 0.689 | 0.163 | 0.617 | Pass |

## Rules

- **No look-ahead.** Predictions for day `D` may only use information public before 09:15 on day `D`.
- **No test-data leakage.** Model selection, feature engineering, hyperparameters, and probability threshold are tuned exclusively on the training dates.

---

**Submitted by:** Arnav Chauhan  
Final Year, IIT Kharagpur
