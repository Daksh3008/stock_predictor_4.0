# src/pipeline/generate_text_report.py
"""
Generate a plain-text backtest summary report (no charts).
Uses the backtest excel file created by backtest.py and writes a short report to stdout or file.
"""
import argparse
import pandas as pd
import numpy as np
from textwrap import fill

def load_sheet(path, sheet):
    try:
        df = pd.read_excel(path, sheet_name=sheet)
        return df
    except Exception:
        return pd.DataFrame()

def summarize_sheet(df):
    if df.empty:
        return "No data"
    df = df.dropna(subset=["actual_price"])
    df["predicted_price"] = pd.to_numeric(df["predicted_price"], errors="coerce")
    df = df.dropna(subset=["predicted_price"])
    if df.empty:
        return "No predictions"
    rmse = np.sqrt(((df["actual_price"] - df["predicted_price"])**2).mean())
    mape = (np.abs((df["predicted_price"] - df["actual_price"]) / df["actual_price"])).mean() * 100
    bias = (df["predicted_price"] - df["actual_price"]).mean()
    directional = (np.sign(df["predicted_price"].diff()) == np.sign(df["actual_price"].diff())).mean()
    s = []
    s.append(f"RMSE: {rmse:.4f}")
    s.append(f"MAPE: {mape:.2f}%")
    s.append(f"Mean bias: {bias:.4f}")
    s.append(f"Directional accuracy: {directional:.2%}")
    return "\n".join(s)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", required=True, help="Backtest excel file")
    parser.add_argument("--out", dest="out", help="Optional output text file")
    args = parser.parse_args()

    sheets = ["LSTM", "LightGBM", "HMM", "GARCH", "Stacked_Method2", "Stacked_Method1"]
    report_lines = []
    report_lines.append(f"Backtest summary for {args.inp}")
    for s in sheets:
        df = load_sheet(args.inp, s)
        report_lines.append(f"\n=== Sheet: {s} ===")
        report_lines.append(summarize_sheet(df))
    report = "\n".join(report_lines)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report written to {args.out}")
    else:
        print(report)

if __name__ == "__main__":
    main()
