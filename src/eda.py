"""Generate descriptive charts from real sampled AML transactions."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import seaborn as sns


def save_eda_figures(frame: pd.DataFrame, output_dir="outputs/figures") -> list[str]:
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    saved = []; sns.set_theme(style="whitegrid")
    y = "IsLaundering"
    counts = frame[y].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Not laundering", "Laundering"], counts.values, color=["#3974c6", "#e45757"])
    ax.set(title="Observed labels in deterministic analysis sample", ylabel="Transactions", xlabel="Target")
    saved.append(_save(fig, root / "class_distribution.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    amount = pd.to_numeric(frame["AmountPaid"], errors="coerce").clip(lower=0)
    cap = amount.quantile(.99)
    for label, color in [(0, "#3974c6"), (1, "#e45757")]:
        ax.hist(amount[frame[y].eq(label)].dropna().clip(upper=cap), bins=80, alpha=.55,
                label="Laundering" if label else "Not laundering", color=color)
    ax.set(title="Amount paid distribution (values capped at sample 99th percentile)", xlabel="AmountPaid", ylabel="Transactions")
    ax.legend(); saved.append(_save(fig, root / "transaction_amount.png"))

    ts = pd.to_datetime(frame["Timestamp"], errors="coerce")
    time_group = frame.assign(_day=ts.dt.floor("D")).groupby("_day", observed=True)[y].agg(["size", "mean"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(time_group.index, time_group["mean"], marker="o", color="#2367d1")
    ax.set(title="Observed laundering fraction by synthetic calendar day", xlabel="Timestamp (source-provided)", ylabel="Laundering fraction")
    fig.autofmt_xdate(); saved.append(_save(fig, root / "laundering_over_time.png"))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(ts.dt.hour.dropna(), bins=24, range=(0, 24), color="#3974c6")
    ax.set(title="Transactions by source timestamp hour", xlabel="Hour of day", ylabel="Transactions")
    saved.append(_save(fig, root / "transactions_by_hour.png"))

    for feature in ["PaymentFormat", "PaymentCurrency", "ReceivingCurrency"]:
        if feature not in frame:
            continue
        group = frame.groupby(feature, dropna=False)[y].agg(["size", "mean"]).sort_values("size", ascending=False).head(25)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(group.index.astype(str), group["mean"], color="#477cc2")
        ax.set(title=f"Observed laundering fraction by {feature} (up to 25 levels)", xlabel=feature, ylabel="Laundering fraction")
        ax.tick_params(axis="x", rotation=35); saved.append(_save(fig, root / f"laundering_by_{feature.lower()}.png"))

    missing = frame.isna().mean().mul(100).sort_values().tail(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(missing.index.astype(str), missing.values, color="#3974c6")
    ax.set(title="Highest missingness in deterministic analysis sample", xlabel="Missing values (%)", ylabel="Feature")
    saved.append(_save(fig, root / "missingness_top20.png"))
    return saved


def _save(fig, path: Path) -> str:
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return str(path)
