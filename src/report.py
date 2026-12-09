"""Builds report/Freight_Rate_Report.docx from the files src/run.py writes."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def table(doc, df, widths=None):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    t.autofit = widths is None
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    if widths:
        for col, w in zip(t.columns, widths):
            col.width = Inches(w)
        for row in t.rows:
            for cell, w in zip(row.cells, widths):
                cell.width = Inches(w)
    return t


def main():
    s = json.loads((OUT / "run_summary.json").read_text())
    bt = pd.read_csv(OUT / "backtest.csv")
    q, m, u = s["quality"], s["market_adjustment"], s["unseen_cities"]
    mean = {r["model"]: r for r in s["backtest_mean"]}
    final = mean["Tree model + market adjustment (final)"]
    tree = mean["Tree model only (route, weight, equipment)"]
    base = mean["Baseline: rate per mile x distance"]

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("Freight rate prediction: approach and validation", 0)
    doc.add_paragraph("Muhammad Izaan Shaikh, Machine Learning Engineer assessment, Spotter")

    doc.add_heading("Summary", 1)
    doc.add_paragraph(
        f"The final model predicts the posted rate with a mean absolute percentage error of {final['MAPE_%']}% "
        f"(${final['MAE_$']:.0f} mean absolute error) on four time-forward backtests that copy the real task: train on "
        f"the months up to a cut-off, predict the next two months. A rate-per-mile baseline scores {base['MAPE_%']}% on the same tests. "
        "The model has two parts: a gradient-boosted tree model for the load itself (route, distance, weight, equipment), "
        "and a separate market adjustment for the daily market index. The quote signal is left out on purpose, for the reason in section 3.")

    doc.add_heading("1. What the data shows", 1)
    for line in [
        "Distance drives the rate: posted rate and distance correlate at 0.91, and the median rate is about $2.15 a mile. "
        "Reefer costs about 12% more than dry van and flatbed about 8% more, for the same lane.",
        "The labelled data covers 1 Jan to 31 Oct 2025 (48,000 loads). The validation file covers 1 Nov to 31 Dec 2025 (12,000 loads), "
        "so the task is a forecast two months past the last label. Any validation has to be time-ordered.",
        f"The validation file has {len(q['validation_new_cities'])} cities that never appear in training "
        f"({', '.join(q['validation_new_cities'])}), in about 12% of its loads. The model therefore uses coordinates, never city names.",
        "Rates drift up through the year by about 5% after removing the market index, and the market index itself rises from 0.93 in "
        "January to 1.30 in May and falls back to about 0.9 in September and October.",
    ]:
        doc.add_paragraph(line, style="List Bullet")

    doc.add_heading("2. Data-quality issues and fixes", 1)
    dq = pd.DataFrame([
        ["Negative weight", q["negative_weight"], "Sign error: the magnitudes match the positive weights, so the absolute value is used."],
        ["Missing weight", q["missing_weight"], "Filled with the median weight for that equipment type (learned on training data only)."],
        ["Missing market index", q["missing_market_index"], "The index is market-wide per day (spread within a day is about 0.025), so the gap is filled with that day's mean."],
        ["Road distance far above straight-line distance", q["distance_far_above_straight_line"],
         "Clean rows sit at 1.06 to 1.45 times the straight-line distance. Rows above 1.45 get the straight-line distance times the usual 1.18 ratio."],
        ["Rate per mile outside $1.20 to $4.00", q["rate_per_mile_outside_band"],
         "Mislabelled rates (some are two to six times the lane's normal rate, others about a third of it). Dropped from training and from backtest scoring; every validation load still gets a prediction."],
    ], columns=["Issue", "Rows (of 48,000)", "Fix"])
    table(doc, dq, widths=[1.7, 0.9, 3.9])
    doc.add_paragraph("Every fill value is learned on the training part of each split and then applied to the held-out part, so nothing leaks from the test months.")

    doc.add_heading("3. Why the quote signal is left out, and the market index is handled apart", 1)
    doc.add_paragraph(
        "Fitting a simple log-rate regression month by month shows the quote signal's effect flips sign: about +0.37 in Jan, Feb, Mar, Jun and Sep, "
        "and about -0.34 in Apr, May, Jul and Oct, mostly in runs of two to seven weeks, with daily switching through August. The flip lines up with the day's average quote signal "
        "(about 2.15 in the positive regime, 1.95 in the negative one). In the validation file that daily average sits at 2.05 every day with a "
        "smaller spread, so the regime cannot be told from the inputs. A model that uses the quote signal scored 1.4% on one backtest and "
        "3.2 to 3.6% on the others, so I removed it.")
    doc.add_paragraph(
        "The market index is real but slippery. A tree model that sees it learns this year's calendar: in September the index was lower "
        "than in January while rates were higher, so it under-predicted September and October by about 3%. The model therefore estimates the index's "
        f"effect within each month only, which removes the yearly drift: about +{m['beta_per_index_point'] * 100:.1f}% on the rate per 1.0 of index. "
        "It then starts from the level of the most recent 60 days and moves with each day's index from there.")

    doc.add_heading("4. Split and validation approach", 1)
    for line in [
        "Time-forward backtests, four of them: train on Jan to May, Jun, Jul or Aug, and score the next two months. This copies the real "
        "task (train to Oct, predict Nov and Dec) and catches models that only work by remembering the calendar. A random split would "
        "have scored the quote-signal model well and hidden the problem above.",
        f"An unseen-city test: hide {len(u['hidden_cities'])} cities from training and score Sep and Oct loads that touch them. MAPE was "
        f"{u['MAPE_%_loads_touching_hidden_cities']}% on those loads against {u['MAPE_%_loads_between_known_cities']}% between known cities, "
        "so the new cities in the validation file should not hurt much.",
        "Mislabelled rates are dropped from the scoring rows too, so the scores measure the model rather than the label noise.",
        "The final model is trained once on all ten months with the same cleaning and settings, then predicts the 12,000 validation loads.",
    ]:
        doc.add_paragraph(line, style="List Bullet")
    res = bt.pivot_table(index=["train_months", "test_months"], columns="model", values="MAPE_%", sort=False).reset_index()
    res.columns = ["Train", "Test", "Baseline MAPE %", "Tree only MAPE %", "Final MAPE %"]
    table(doc, res)
    doc.add_paragraph(
        f"Mean over the four backtests: baseline {base['MAPE_%']}%, tree model alone {tree['MAPE_%']}%, final model {final['MAPE_%']}%. "
        "The market adjustment helps most when the market moves fast (Jun to Jul) and costs a little in Sep to Oct, when the index fell while "
        "rates kept drifting up; on average it lowers the error by about 0.4 points.")

    doc.add_heading("5. December prediction chart", 1)
    doc.add_paragraph(
        "One fixed load, Lexington to Fort Wayne, 360 miles, dry van, 32,000 lb; only the date changes. The chart inputs carry no market index, "
        "so each day uses that day's mean market index from the validation file. The weekly rise and fall comes from that index, which has "
        f"a seven-day cycle in December. Predictions run from ${s['december']['min']:.0f} to ${s['december']['max']:.0f} "
        "(about $2.27 to $2.32 a mile); dry van loads on this lane in training had a median of $2.23 a mile.")
    doc.add_picture(str(OUT / "scorer_results" / "candidate_december.png"), width=Inches(6.5))

    doc.add_heading("6. Limits and next steps", 1)
    for line in [
        "The level for Nov and Dec rests on Sep and Oct. If December has a holiday surge, ten months of data cannot show it.",
        "With the quote signal's regime labelled by Spotter, it would become a strong feature (in the one backtest where the regime held steady, it cut the error by about 0.6 points).",
        "Lane-level history (recent rates on the same origin and destination) would help busy lanes; I kept the model on coordinates so new cities still work.",
    ]:
        doc.add_paragraph(line, style="List Bullet")

    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    doc.save(out / "Freight_Rate_Report.docx")
    print("wrote", out / "Freight_Rate_Report.docx")


if __name__ == "__main__":
    main()
