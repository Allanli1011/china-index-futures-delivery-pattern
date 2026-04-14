"""
Optimize reversal strategy timing by analyzing cumulative spread changes.

Key questions:
1. When to start shorting? (T-10 vs T-7 vs T-5)
2. When to exit short / go long? (T-0 vs T-2 vs T+1 vs T+3)
3. When to exit long? (T+10 vs T+7 vs T+5)

Analysis: For each entry/exit combination, compute cumulative PnL across all cycles.
"""

import sys

sys.path.insert(0, ".")

import pickle
import os
import pandas as pd
import numpy as np
from itertools import product
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

DATA_DIR = r"C:\Users\李伦\Documents\delivery-pattern\data\processed"
OUTPUT_DIR = r"C:\Users\李伦\Documents\delivery-pattern\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(DATA_DIR, "spread_results_cffex.pkl"), "rb") as f:
    results = pickle.load(f)


def optimize_timing(results, variety, spread_type, is_near_month=False):
    """
    Test different entry/exit timing combinations.

    For surviving pairs: test short entry day, short exit day, long exit day
    For near-month pairs: test short entry day, short exit day (no long leg)

    Returns DataFrame with timing combinations and their cumulative PnL.
    """
    key = (variety, spread_type)
    if key not in results:
        return None

    info = results[key]

    # Test short entry: T-10, T-8, T-6, T-5
    short_entries = [-10, -8, -6, -5]
    # Test short exit / go long: T-3, T-2, T-1, T-0, T+1, T+2
    short_exits = [-3, -2, -1, 0, 1, 2]
    # Test long exit (surviving only): T+5, T+7, T+10
    long_exits = [5, 7, 10]

    all_cycles_pnl = []

    for cycle_idx, spread_df in enumerate(info["data"]):
        for se in short_entries:
            for sx in short_exits:
                if sx <= se:  # Exit must be after entry
                    continue

                # Short PnL: -(spread_at_exit - spread_at_entry) = spread_entry - spread_exit
                short_data = spread_df[
                    (spread_df["trading_days"] >= se)
                    & (spread_df["trading_days"] <= sx)
                ]
                if len(short_data) < 2:
                    continue

                spread_at_entry = short_data.iloc[0]["spread"]
                spread_at_exit = short_data.iloc[-1]["spread"]
                short_pnl = spread_at_entry - spread_at_exit

                if is_near_month:
                    total_pnl = short_pnl
                    all_cycles_pnl.append(
                        {
                            "short_entry": se,
                            "short_exit": sx,
                            "long_exit": None,
                            "short_pnl": short_pnl,
                            "long_pnl": 0.0,
                            "total_pnl": total_pnl,
                            "cycle": cycle_idx,
                        }
                    )
                else:
                    for le in long_exits:
                        if le <= sx:
                            continue

                        long_data = spread_df[
                            (spread_df["trading_days"] >= sx)
                            & (spread_df["trading_days"] <= le)
                        ]
                        if len(long_data) < 2:
                            continue

                        spread_at_long_entry = long_data.iloc[0]["spread"]
                        spread_at_long_exit = long_data.iloc[-1]["spread"]
                        long_pnl = spread_at_long_exit - spread_at_long_entry

                        total_pnl = short_pnl + long_pnl
                        all_cycles_pnl.append(
                            {
                                "short_entry": se,
                                "short_exit": sx,
                                "long_exit": le,
                                "short_pnl": short_pnl,
                                "long_pnl": long_pnl,
                                "total_pnl": total_pnl,
                                "cycle": cycle_idx,
                            }
                        )

    if not all_cycles_pnl:
        return None

    df_pnl = pd.DataFrame(all_cycles_pnl)
    # Replace None with -999 sentinel (pandas groupby drops None/NaN groups)
    df_pnl["long_exit"] = df_pnl["long_exit"].fillna(-999)

    # Aggregate by timing
    timing_results = (
        df_pnl.groupby(["short_entry", "short_exit", "long_exit"])
        .agg(
            total_pnl=("total_pnl", "sum"),
            avg_pnl=("total_pnl", "mean"),
            win_rate=("total_pnl", lambda x: (x > 0).mean() * 100),
            short_total=("short_pnl", "sum"),
            long_total=("long_pnl", "sum"),
            n_cycles=("total_pnl", "count"),
        )
        .reset_index()
    )
    # Restore None for display
    timing_results["long_exit"] = timing_results["long_exit"].replace(-999, None)

    timing_results["max_drawdown"] = timing_results.apply(
        lambda row: compute_max_dd(
            df_pnl, row["short_entry"], row["short_exit"], row["long_exit"]
        ),
        axis=1,
    )

    return timing_results


def compute_max_dd(df_pnl, se, sx, le):
    """Compute max drawdown for a specific timing combination."""
    # Handle sentinel value
    le_filter = le if le is not None else -999
    subset = df_pnl[
        (df_pnl["short_entry"] == se)
        & (df_pnl["short_exit"] == sx)
        & (df_pnl["long_exit"] == le_filter)
    ].sort_values("cycle")

    if subset.empty:
        return 0

    cum = subset["total_pnl"].cumsum()
    dd = (cum - cum.cummax()).min()
    return dd


def plot_timing_heatmap(all_results, variety):
    """Plot timing optimization heatmaps."""
    timing_data = all_results.get(variety, {})
    if not timing_data:
        return

    # For surviving pairs
    surviving_types = ["季月1-次近", "季月2-次近", "季月2-季月1"]
    near_month_types = ["次近-近月", "季月1-近月", "季月2-近月"]

    # Plot near-month timing: short_entry x short_exit
    for spread_type in near_month_types:
        key = (variety, spread_type)
        if key not in results or not results[key].get("near_month", True):
            continue
        opt = timing_data.get(spread_type)
        if opt is None:
            continue

        pivot = opt.pivot_table(
            index="short_entry", columns="short_exit", values="total_pnl", aggfunc="sum"
        )
        pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(
            pivot.values,
            aspect="auto",
            cmap="RdYlGn",
            vmin=pivot.values.min(),
            vmax=pivot.values.max(),
        )
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"T{v}" if v < 0 else f"T+{v}" for v in pivot.index])
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"T{v}" if v < 0 else f"T+{v}" for v in pivot.columns])
        ax.set_xlabel("Short Exit Day")
        ax.set_ylabel("Short Entry Day")
        ax.set_title(f"{variety} - {spread_type}\n累计收益 (做空腿)", fontweight="bold")
        plt.colorbar(im, ax=ax, label="Total PnL (points)")

        # Annotate
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if pd.notna(val):
                    color = (
                        "white" if abs(val) > abs(pivot.values.max()) * 0.5 else "black"
                    )
                    ax.text(
                        j,
                        i,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=color,
                        fontweight="bold",
                    )

        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"{variety}_{spread_type}_timing_nearmonth.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    # Plot surviving timing: short_exit x long_exit (fixed short_entry=T-10)
    for spread_type in surviving_types:
        key = (variety, spread_type)
        if key not in results or results[key].get("near_month", True):
            continue
        opt = timing_data.get(spread_type)
        if opt is None:
            continue

        # Filter for short_entry = -10
        opt_t10 = opt[opt["short_entry"] == -10]
        if opt_t10.empty:
            continue

        pivot = opt_t10.pivot_table(
            index="short_exit", columns="long_exit", values="total_pnl", aggfunc="sum"
        )
        pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(
            pivot.values,
            aspect="auto",
            cmap="RdYlGn",
            vmin=pivot.values.min(),
            vmax=pivot.values.max(),
        )
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"T{v}" if v < 0 else f"T+{v}" for v in pivot.index])
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"T+{v}" for v in pivot.columns])
        ax.set_xlabel("Long Exit Day")
        ax.set_ylabel("Short Exit Day (进入做多)")
        ax.set_title(
            f"{variety} - {spread_type}\n累计收益 (做空T-10, 做多)", fontweight="bold"
        )
        plt.colorbar(im, ax=ax, label="Total PnL (points)")

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if pd.notna(val):
                    color = (
                        "white" if abs(val) > abs(pivot.values.max()) * 0.5 else "black"
                    )
                    ax.text(
                        j,
                        i,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=color,
                        fontweight="bold",
                    )

        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"{variety}_{spread_type}_timing_surviving.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()


def print_optimal_timings(all_results, varieties):
    """Print the best timing for each variety-spread combination."""
    print("\n" + "=" * 80)
    print("最优开平仓时间")
    print("=" * 80)

    for variety in varieties:
        timing_data = all_results.get(variety, {})
        if not timing_data:
            continue

        print(f"\n--- {variety} ---")

        for spread_type in sorted(timing_data.keys()):
            opt = timing_data[spread_type]
            if opt is None or opt.empty:
                continue

            # Best by total PnL
            best = opt.sort_values("total_pnl", ascending=False).head(1).iloc[0]
            se = int(best["short_entry"])
            sx = int(best["short_exit"])
            le = int(best["long_exit"]) if pd.notna(best["long_exit"]) else None

            if le is None:
                print(f"\n  {spread_type} (仅做空至平仓):")
                print(f"    最佳: T{se}做空 → T{sx}平仓")
                print(
                    f"    累计收益: {best['total_pnl']:+.1f} 点, 胜率: {best['win_rate']:.1f}%, 回撤: {best['max_drawdown']:.1f}"
                )
            else:
                print(f"\n  {spread_type} (做空+做多):")
                print(f"    最佳: T{se}做空 → T{sx}平仓反手多 → T+{le}平仓")
                print(
                    f"    累计收益: {best['total_pnl']:+.1f} 点, 胜率: {best['win_rate']:.1f}%, 回撤: {best['max_drawdown']:.1f}"
                )
                print(
                    f"    做空收益: {best['short_total']:+.1f}, 做多收益: {best['long_total']:+.1f}"
                )

            # Show top 5
            print(f"    Top 5 timing:")
            top5 = opt.sort_values("total_pnl", ascending=False).head(5)
            for _, row in top5.iterrows():
                se2 = int(row["short_entry"])
                sx2 = int(row["short_exit"])
                le2 = int(row["long_exit"]) if pd.notna(row["long_exit"]) else None
                if le2 is None:
                    print(
                        f"      T{se2}空→T{sx2}平: {row['total_pnl']:+.1f} (胜率{row['win_rate']:.0f}%)"
                    )
                else:
                    print(
                        f"      T{se2}空→T{sx2}平→T+{le2}平: {row['total_pnl']:+.1f} (胜率{row['win_rate']:.0f}%)"
                    )


def run_optimization(results, varieties):
    """Run timing optimization for all variety-spread combinations."""
    all_results = {}

    for variety in varieties:
        variety_results = {}
        for spread_type in [
            "次近-近月",
            "季月1-近月",
            "季月2-近月",
            "季月1-次近",
            "季月2-次近",
            "季月2-季月1",
        ]:
            key = (variety, spread_type)
            if key not in results:
                continue

            is_near_month = results[key].get("near_month", False)
            opt = optimize_timing(results, variety, spread_type, is_near_month)
            if opt is not None:
                variety_results[spread_type] = opt

        all_results[variety] = variety_results

    return all_results


if __name__ == "__main__":
    print("Running timing optimization...")
    timing_results = run_optimization(results, ["IF", "IC", "IH", "IM"])

    print_optimal_timings(timing_results, ["IF", "IC", "IH", "IM"])

    print("\nGenerating timing heatmaps...")
    for variety in ["IF", "IC", "IH", "IM"]:
        plot_timing_heatmap(timing_results, variety)

    print(f"\nTiming heatmaps saved to {OUTPUT_DIR}/")

    # Save timing results
    timing_path = os.path.join(DATA_DIR, "timing_optimization_results.pkl")
    with open(timing_path, "wb") as f:
        pickle.dump(timing_results, f)
    print(f"Saved timing results to {timing_path}")
