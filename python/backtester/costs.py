"""Indian cash-equity delivery cost model (statutory + broker + market impact).

Statutory rates are the ones published by NSE / a discount broker's schedule
and were read from those pages on 2026-11-30 (see README "Sources").  They are
*today's* rates applied to the whole sample.  Exchange charges and stamp duty
were different in earlier years (stamp duty was state-wise before 1 July 2020),
but STT, the dominant item, has been 0.1% on each side of a delivery trade for
the whole period, so the error is a few tenths of a basis point per trade.

Everything under "assumptions" is a modelling choice, NOT a published number,
and is the thing to stress with ``scaled()`` (the dashboard shows 0x-4x).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

CRORE = 1e7


@dataclass(frozen=True)
class CostModel:
    # --- published / verifiable -------------------------------------------
    stt: float = 0.001                 # 0.1% on BOTH buy and sell, delivery
    exch_txn: float = 0.00307 / 100    # NSE cash-market transaction charge
    sebi: float = 10 / CRORE           # Rs 10 per crore
    stamp_buy: float = 0.015 / 100     # buyer only
    ipft: float = 0.01 / CRORE         # NSE investor protection fund, Rs 0.01/crore
    gst: float = 0.18                  # on brokerage + exchange charge + SEBI fee
    dp_per_sell_scrip: float = 15.34   # Rs per scrip per day with a sell, GST included
    brokerage: float = 0.0             # Zerodha: zero on delivery. Set >0 for a full-service broker
    # --- assumptions (not published) --------------------------------------
    half_spread: float = 0.0005        # 5 bp half-spread for index-heavyweight stocks
    impact_k: float = 0.5              # square-root impact coefficient
    max_participation: float = 0.05    # never trade more than 5% of 20d average daily value
    slippage_scale: float = 1.0        # multiplier used for the cost-sensitivity grid

    def scaled(self, mult: float) -> "CostModel":
        """Scale *every* cost (statutory, broker, DP, slippage) by ``mult``."""
        return replace(
            self, stt=self.stt * mult, exch_txn=self.exch_txn * mult, sebi=self.sebi * mult,
            stamp_buy=self.stamp_buy * mult, ipft=self.ipft * mult,
            dp_per_sell_scrip=self.dp_per_sell_scrip * mult, brokerage=self.brokerage * mult,
            slippage_scale=self.slippage_scale * mult,
        )

    # ------------------------------------------------------------------
    def fees(self, buy_value: np.ndarray, sell_value: np.ndarray) -> dict[str, float]:
        """Rupee fees for one day's orders (arrays are per-stock traded values, >= 0)."""
        b, s = float(np.sum(buy_value)), float(np.sum(sell_value))
        turnover = b + s
        brokerage = self.brokerage * turnover
        exch = self.exch_txn * turnover
        sebi = self.sebi * turnover
        gst = self.gst * (brokerage + exch + sebi)
        n_sell_scrips = int(np.count_nonzero(np.asarray(sell_value) > 0))
        return {
            "stt": self.stt * turnover,
            "exchange": exch,
            "sebi": sebi,
            "stamp": self.stamp_buy * b,
            "ipft": self.ipft * turnover,
            "gst": gst,
            "brokerage": brokerage,
            "dp": self.dp_per_sell_scrip * n_sell_scrips,
        }

    def slippage_frac(self, value: np.ndarray, adv_value: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Fractional price concession: half-spread + k * sigma * sqrt(value / ADV)."""
        part = np.divide(value, adv_value, out=np.zeros_like(value, dtype=float), where=adv_value > 0)
        return self.slippage_scale * (self.half_spread + self.impact_k * sigma * np.sqrt(part))

    def round_trip_fraction(self) -> float:
        """Statutory round-trip cost as a fraction of traded value (no slippage, no DP)."""
        one = {"v": np.array([1.0])}
        buy = sum(v for k, v in self.fees(one["v"], np.array([0.0])).items() if k != "dp")
        sell = sum(v for k, v in self.fees(np.array([0.0]), one["v"]).items() if k != "dp")
        return buy + sell
