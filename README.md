# Freight rate prediction

Predicts the posted rate for a truckload from its route, weight, equipment and the daily market index.

- Final predictions: [`validation_predictions.csv`](validation_predictions.csv) (12,000 loads, `load_id,predicted_rate`)
- Report with the validation approach and the December chart: [`report/Freight_Rate_Report.pdf`](report/Freight_Rate_Report.pdf) (also `.docx`)
- December chart inputs, filled: [`outputs/december_chart_inputs.csv`](outputs/december_chart_inputs.csv)

## Result

Four time-forward backtests (train up to a month, predict the next two, as the real task does):

| Model | Mean MAPE | Mean MAE |
|---|---|---|
| Baseline: median rate per mile for the equipment x distance | 8.18% | $172 |
| Tree model on route, weight and equipment | 2.86% | $69 |
| **Tree model + market adjustment (final)** | **2.46%** | **$58** |

Per-split numbers are in `outputs/backtest.csv`.

## Approach in short

1. **Clean** (`src/prep.py`): absolute value for negative weights, equipment median for missing weights, the day's mean for a missing market index, a straight-line-based distance where the recorded distance is far too long, and training rows with a rate per mile outside $1.20 to $4.00 dropped as mislabelled. Fill values are learned on training data only.
2. **Tree model** (`src/model.py`): LightGBM on log(rate) with absolute-error loss, using only features that do not change with the calendar: coordinates, distance, straight-line distance, direction, weight and equipment. Coordinates instead of city names, because 8 validation cities never appear in training.
3. **Market adjustment**: the daily market index moves the rate by about +11% per 1.0 of index. That effect is estimated within each month so the yearly drift cannot leak in, and predictions start from the level of the last 60 training days.
4. **Quote signal is not used**: its effect flips sign between regimes lasting weeks (+0.37 vs -0.34 in month-by-month fits), and the validation file gives no way to tell which regime it is in. Details in the report.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/run.py      # backtests, final training, both prediction files (about 1 minute)
.venv/bin/python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv --output-dir outputs/scorer_results
.venv/bin/python src/report.py   # rebuilds report/Freight_Rate_Report.docx
```

`data/` holds the four CSV files from the assessment. `score.py` and `docs/` are the provided scorer and instructions, unchanged.

## Layout

```
src/prep.py       loading, cleaning, features
src/model.py      tree model + market adjustment
src/backtest.py   time-forward backtests and the unseen-city test
src/run.py        end-to-end run, writes the outputs
src/report.py     builds the report
```
