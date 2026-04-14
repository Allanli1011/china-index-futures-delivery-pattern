"""
Print timing optimization summary for both surviving and near-month pairs.
"""

import sys

sys.path.insert(0, ".")

import pickle
import os
import pandas as pd
from scripts.step3_timing_optimization import optimize_timing

DATA_DIR = r"C:\Users\李伦\Documents\delivery-pattern\data\processed"

with open(os.path.join(DATA_DIR, "spread_results_cffex.pkl"), "rb") as f:
    results = pickle.load(f)

with open(os.path.join(DATA_DIR, "timing_optimization_results.pkl"), "rb") as f:
    timing_results = pickle.load(f)

print()
print("=" * 90)
print("最优开平仓时间（存活合约对：T-10做空 -> 反手做多 -> 平仓）")
print("=" * 90)
print()

header = "{:>6s} | {:>14s} | {:>16s} | {:>14s} | {:>8s} | {:>6s} | {:>8s}".format(
    "品种", "价差", "做空入场->出场", "做多入场->出场", "累计", "胜率", "回撤"
)
print(header)
print("-" * 90)

for variety in ["IF", "IC", "IH", "IM"]:
    if variety not in timing_results:
        continue
    for spread_type, opt in timing_results[variety].items():
        if opt is None or opt.empty:
            continue
        has_long = opt["long_exit"].notna().any()
        if not has_long:
            continue

        best = opt.sort_values("total_pnl", ascending=False).head(1).iloc[0]
        se = int(best["short_entry"])
        sx = int(best["short_exit"])
        le = int(best["long_exit"]) if pd.notna(best["long_exit"]) else None
        se_str = "T{}".format(se) if se < 0 else "T+{}".format(se)
        sx_str = "T{}".format(sx) if sx < 0 else "T+{}".format(sx)
        le_str = "T+{}".format(le) if le is not None else "N/A"

        row = "{:>6s} | {:>14s} | {} -> {:>4s} | {} -> {} | {:>+8.0f} | {:>5.0f}% | {:>+8.0f}".format(
            variety,
            spread_type,
            se_str,
            sx_str,
            sx_str,
            le_str,
            best["total_pnl"],
            best["win_rate"],
            best["max_drawdown"],
        )
        print(row)

print()
print("=" * 90)
print("近月合约（仅做空至T-0平仓）最优平仓时间")
print("=" * 90)
print()

header2 = "{:>6s} | {:>14s} | {:>12s} | {:>8s} | {:>6s} | {:>8s}".format(
    "品种", "价差", "做空", "累计", "胜率", "回撤"
)
print(header2)
print("-" * 70)

for variety in ["IF", "IC", "IH", "IM"]:
    for spread_type in ["次近-近月", "季月1-近月", "季月2-近月"]:
        key = (variety, spread_type)
        if key not in results:
            continue
        if not results[key].get("near_month", False):
            continue

        opt = optimize_timing(results, variety, spread_type, is_near_month=True)
        if opt is None or opt.empty:
            print("{:>6s} | {:>14s} | NO DATA".format(variety, spread_type))
            continue

        best = opt.sort_values("total_pnl", ascending=False).head(1).iloc[0]
        se = int(best["short_entry"])
        sx = int(best["short_exit"])
        se_str = "T{}".format(se) if se < 0 else "T+{}".format(se)
        sx_str = "T{}".format(sx) if sx < 0 else "T+{}".format(sx)

        row = "{:>6s} | {:>14s} | {} -> {} | {:>+8.0f} | {:>5.0f}% | {:>+8.0f}".format(
            variety,
            spread_type,
            se_str,
            sx_str,
            best["total_pnl"],
            best["win_rate"],
            best["max_drawdown"],
        )
        print(row)

print()
print("=" * 90)
print("关键发现")
print("=" * 90)
print()
print("1. 做空入场: T-10 或 T-8 通常最优，尽早入场捕获完整收敛趋势")
print("2. 做空出场/反手做多: T-2 到 T+2 是最佳窗口")
print("   - IF/IC/IM: T-2 到 T-1 最优")
print("   - IH: T+1 到 T+2 最优（延迟反手）")
print("3. 做多出场: T+5 几乎对所有组合最优")
print("   - T+10 反而不如 T+5，说明交割后第5个交易日左右是做多最佳退出点")
print("4. T+5 出场优于 T+10 的原因:")
print("   - 交割后5-7天价差趋势最明显")
print("   - T+5 之后价差开始新的均值回归趋势，继续持有反而侵蚀利润")
print()
print("最优策略建议: T-10 做空 -> T-2 平仓反手多 -> T+5 平仓")
