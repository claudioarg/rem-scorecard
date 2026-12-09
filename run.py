"""Rebuild every table and figure.  Usage: python run.py [--download]"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scorecard.data import download, load_actuals, load_forecasts
from scorecard.evaluate import build_panel, by_year, scorecard

ROOT = Path(__file__).parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
LABELS = {"inflation": "Monthly inflation (error in percentage points)",
          "fx": "Wholesale exchange rate (error in % of outcome)"}


def main():
    warnings.filterwarnings("ignore", message="Cannot parse header or footer")
    if "--download" in sys.argv or not (DATA / "rem.xlsx").exists():
        download(DATA)
    RESULTS.mkdir(exist_ok=True)
    for variable, label in LABELS.items():
        panel = build_panel(load_forecasts(DATA / "rem.xlsx", variable),
                            load_actuals(DATA, variable), relative=variable == "fx",
                            naive_lag=0 if variable == "fx" else 1)
        panel = panel[panel["target"] >= "2017-01"]  # national CPI starts in 2017
        table = scorecard(panel, levels=variable == "inflation")
        years = by_year(panel, horizon=3)
        panel.to_csv(RESULTS / f"{variable}_panel.csv", index=False)
        table.to_csv(RESULTS / f"{variable}_scorecard.csv", index=False, float_format="%.4f")
        years.to_csv(RESULTS / f"{variable}_by_year.csv", index=False, float_format="%.3f")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(years["year"] - 0.2, years["mae"], width=0.4, label="REM median")
        ax.bar(years["year"] + 0.2, years["naive_mae"], width=0.4, label="Naive benchmark")
        ax.set_title(f"{label}\nMean absolute error, 3 months ahead", fontsize=10)
        ax.set_xticks(years["year"])
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(RESULTS / f"{variable}_error_by_year.png", dpi=150)
        plt.close(fig)

        print(f"\n== {label}: targets {panel['target'].min()} to {panel['target'].max()}")
        print(table.round(3).to_string(index=False))
        print(years.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
