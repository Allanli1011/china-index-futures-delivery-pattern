"""
Step 1: Get CFFEX daily contract data and save to file.
Only fetches trading days identified from IF continuous contract.
"""

import sys

sys.path.insert(0, ".")

import akshare as ak
import pandas as pd
import logging
import pickle
import os

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed"
)
os.makedirs(DATA_DIR, exist_ok=True)


def get_all_cffex_trading_dates(varieties, start_date, end_date):
    """
    Get CFFEX daily data by iterating through actual trading days.
    Uses IF continuous contract to determine trading days.
    """
    logger.info(
        f"Getting IF continuous data to identify trading days: {start_date} to {end_date}"
    )
    if_continuous = ak.futures_zh_daily_sina(symbol="IF0")
    if_continuous["date"] = pd.to_datetime(if_continuous["date"])
    mask = (if_continuous["date"] >= start_date) & (if_continuous["date"] <= end_date)
    trading_dates = sorted(if_continuous[mask]["date"].dt.strftime("%Y%m%d").tolist())
    logger.info(f"Found {len(trading_dates)} trading days")

    daily_contracts = {}
    for i, date_str in enumerate(trading_dates):
        try:
            df = ak.futures_hist_daily_cffex(date=date_str)
            variety_contracts = {}
            for variety in varieties:
                variety_df = df[df["variety"] == variety]
                if not variety_df.empty:
                    variety_contracts[variety] = variety_df[
                        ["symbol", "close", "volume", "open_interest"]
                    ].to_dict("records")
            if variety_contracts:
                daily_contracts[date_str] = variety_contracts
            if (i + 1) % 100 == 0:
                logger.info(f"Progress: {i + 1}/{len(trading_dates)} trading days")
        except Exception as e:
            logger.debug(f"Failed to get CFFEX data for {date_str}: {e}")

    logger.info(f"Got contract data for {len(daily_contracts)} trading days")
    return daily_contracts


if __name__ == "__main__":
    logger.info("Fetching CFFEX daily contract data (trading days only)...")
    cffex_daily = get_all_cffex_trading_dates(
        ["IF", "IC", "IH", "IM"], "20200101", "20260410"
    )

    # Save
    cffex_path = os.path.join(DATA_DIR, "cffex_daily_contracts.pkl")
    with open(cffex_path, "wb") as f:
        pickle.dump(cffex_daily, f)
    logger.info(f"Saved CFFEX data to {cffex_path}")

    # Show summary
    print(f"\nTotal trading days: {len(cffex_daily)}")
    for v in ["IF", "IC", "IH", "IM"]:
        days_with_v = sum(1 for d in cffex_daily.values() if v in d)
        logger.info(f"{v}: present in {days_with_v} days")

    # Show delivery dates found
    for v in ["IF", "IC", "IH", "IM"]:
        delivery_dates = []
        prev_contracts = None
        for date_str in sorted(cffex_daily.keys()):
            if v not in cffex_daily[date_str]:
                continue
            current = set(c["symbol"] for c in cffex_daily[date_str][v])
            if prev_contracts is not None:
                disappeared = prev_contracts - current
                if disappeared:
                    delivery_dates.append((date_str, disappeared))
            prev_contracts = current
        logger.info(f"{v}: {len(delivery_dates)} deliveries")
        for d, exp in delivery_dates[-3:]:
            logger.info(f"  {d}: expired {exp}")
