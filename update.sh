#!/usr/bin/env sh
# Bring the data up to date (no dates to edit) and rebuild prices.csv.
# Optional: put your own tickers, one per line, in my_stocks.txt to also build a custom universe.
cd "$(dirname "$0")" || exit 1
python3 -m pip install --quiet numpy
EXTRA=""; [ -f my_stocks.txt ] && EXTRA="--symbols-file my_stocks.txt"
PYTHONPATH=python python3 python/scripts/update_data.py --bhav nse_bhav --out data/real $EXTRA
