# Indian equity backtester

A backtester for Indian equities that is built **not to flatter itself**. The point of the project is less the strategies than the machinery around them: which mistakes inflate a backtest, and how to measure and remove each one.

**Live dashboard:** https://indian-equity-backtester-virinchi8.vercel.app

> **Status: the engine is finished and tested; the results below are on a *simulated* market, not on Indian data.** I could not reach NSE or any price source from the environment this was built in, so no real-market numbers exist yet. Section [Running it on real NSE data](#running-it-on-real-nse-data) is the path to them. Until real results are added here, nothing on this page is a claim about the Indian market.

## What it does

| Problem in naive backtests | What this does about it |
|---|---|
| Survivorship: only today's stocks are tested | Index membership is **point in time** (who was in the Nifty 50 *on that date*); delisted holdings are sold at their last price, so terminal losses are realised |
| Look-ahead | A decision at the close of day *t* sees a read-only view that stops at *t* and fills at the **open of *t*+1**. A test deletes all data after *t* and requires every earlier decision to be unchanged |
| Free trading | Statutory Indian delivery costs (STT, exchange, SEBI, stamp, GST, DP) plus a spread / square-root-impact model and a participation cap |
| Overfitting by tuning | **Walk-forward**: parameters chosen on the previous 3 years, traded for the next year, portfolio carried across so switching costs are paid |
| A single Sharpe number | Block-bootstrap confidence interval, probabilistic and **deflated Sharpe** (counting every configuration tried), alpha/beta against the benchmark |
| Silent bugs | 98 Python + 10 JS tests, and **24 hand-made bugs** (fill at the wrong time, leak tomorrow's price, charge stamp duty on sells, ...) that the suite must catch |

## Results on the simulated market

The simulator (`backtester/synthetic.py`) has a market factor with volatility regimes, fat tails, overnight gaps, delistings with terminal losses, and a point-in-time index (the 50 largest listed stocks, reconstituted twice a year). It exists because **with a market you built, you know the right answer**: one world has a planted momentum edge, the other has no edge at all.

![equity curves](docs/equity_curves.png)

| Fixed parameters, 2,220 days after costs | Sharpe (95% CI) | CAGR | Max drawdown | Alpha vs equal-weight (t) |
|---|---|---|---|---|
| Planted world: momentum 12-1, top 15 | 1.12 [0.38, 1.84] | 27.2% | −28.7% | +10.7% (5.4) |
| Planted world: equal-weight benchmark | 0.55 [−0.18, 1.27] | 14.4% | −33.6% | n/a |
| Null world: momentum 12-1, top 15 | 0.44 [−0.29, 1.16] | 12.9% | −36.0% | +0.9% (0.5) |
| Null world: equal-weight benchmark | 0.41 [−0.31, 1.15] | 12.0% | −35.6% | n/a |

The engine finds the planted edge (alpha t = 5.4) and finds nothing where nothing exists (t = 0.5). Note how wide the Sharpe intervals are even with nearly nine years of daily data: a Sharpe of 0.44 and 0.41 are indistinguishable, and so are 1.12 and 0.55 at 95%. Without the interval you would report a "momentum beats the market" story in the null world too.

### The winner of the training window has no edge afterwards

![selection bias](docs/selection_bias.png)

Averaged over 16 simulated markets with **no edge**, the configuration that won each 3-year training window showed a Sharpe of 0.28 in that window and 0.02 in the following year. The whole gap is selection bias. In the planted world, momentum's edge survives (1.27 in sample, 0.94 out of sample) while low-volatility and reversal, which have no edge there, decay or lose money.

Deflated Sharpe (Bailey and López de Prado), computed on beta-hedged returns so market drift is not mistaken for skill, averaged over the 16 null markets: 0.28 for the best momentum configuration (nothing to see). In the planted world: 1.00. The deflation uses the dispersion of the Sharpe ratios of all 18 configurations tried; because configurations of one family are highly correlated this undercounts the effective number of independent trials, so it is a lenient test. In the single null world shown on the dashboard it still reads 0.79, below the usual 0.95 bar but not far from it; that is a fair picture of how much work one extra caveat does.

### Costs, survivorship, leaks

![costs and survivorship](docs/costs_survivorship.png)

- **Costs**: statutory round trip is about 22 bp of traded value before slippage. A short-term-reversal rule that turns its book over 7.5 times a year loses about 3% a year to costs and has a negative net Sharpe; momentum, at 2 times a year, survives costs of 4x the modelled schedule.
- **Survivorship**: the same equal-weight strategy on the same prices overstates annual return by **4.5%** on average (8 markets with delistings) when run only on stocks still trading at the end. The effect size depends on the simulated delisting rate; it demonstrates the mechanism and its sign, not a number for India.
- **Look-ahead**: letting a strategy see 21 days ahead lifts the Sharpe from 1.50 to 6.21, which is what a leak looks like. The test suite uses the engine-level guarantee instead: delete the future and no past decision changes.

![walk-forward](docs/walk_forward.png)

## Indian trading costs

Delivery trades on the NSE cash segment. Rates read on 2026-11-30 from [Zerodha's charge schedule](https://zerodha.com/charges) and cross-checked against [NSE's own levy page](https://www.nseindia.com/static/invest/first-time-investor-sebi-turnover-fees-stt-other-levies) and [NSE circular NSE/FA/73061](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf) (revision of transaction charges, 27 Feb 2026):

| Item | Rate used |
|---|---|
| Securities transaction tax | 0.1% on buy **and** sell |
| NSE transaction charge | 0.00307% of turnover |
| SEBI turnover fee | ₹10 per crore |
| Stamp duty | 0.015% on the **buy** side only |
| GST | 18% on (brokerage + exchange charge + SEBI fee); not on STT or stamp duty |
| Depository (DP) charge | ₹15.34 per stock sold per day (₹3.50 CDSL + ₹9.50 broker + GST) |
| Brokerage | ₹0 (discount broker; delivery) |

**Not published numbers (assumptions):** a 5 bp half-spread, a square-root impact coefficient of 0.5, and a 5% participation cap. These are the most uncertain costs and the dashboard stresses them (0x to 4x). Today's statutory rates are applied to the whole history; exchange charges and stamp duty were different in earlier years (stamp duty was state-wise before 1 July 2020), while STT, the dominant item, was not.

## Point-in-time Nifty 50

`data/nifty50_changes_raw.csv` is the Wikipedia index-change table, copied verbatim (55 rows, 2009 to 2025). It is noisy, so three cleaning rules are applied and recorded in `backtester/membership.py`: row 17 (a Wipro/NMDC "demerger") contradicts the rest of the table and is dropped; two companies appear under two names (Sesa Goa = Vedanta, Jaiprakash = JP Associates); and **18 undated rows inherit the date of the dated row above them** (the table dates the first swap of a rebalance and leaves the rest blank; this is an inference, flagged per row).

The check: start from the current 50 constituents, undo every change backwards, replay forwards, and require exactly 50 members after every step with every addition absent and every removal present. This **does** catch missing, duplicated, contradictory and misnamed rows (it is how rows 17, 5 and 9 were found). It **cannot** catch a wrong effective date on a well-formed swap; a test pins that limitation so nobody over-claims. Before relying on any result, compare against NSE's index-replacement circulars.

## Running it on real NSE data

I could not reach NSE from the build environment, so the downloader and parser are tested on fixtures I wrote from documentation, **not on live files**. Run them on your own machine:

```bash
cd python && pip install -e ".[dev]"
python scripts/fetch_bhavcopy.py --probe 2024-03-05                       # which file layout answers? prints its header
python scripts/fetch_bhavcopy.py --start 2012-01-02 --end 2025-12-31 --out ~/nse_bhav
python scripts/build_real_dataset.py --bhav ~/nse_bhav --out ../data/real
python scripts/make_results.py --real ../data/real/prices.csv
```

`build_real_dataset.py` writes a `report.txt` listing every corporate-action adjustment it made and every day an index member had no price. **Read it**: it is the verification of the symbol map (`data/nifty50_symbols.csv`, written from memory for the historical tickers, flagged `recalled`). The parser matches columns by name and raises with the header it saw if the layout is unknown. Splits and bonuses are neutralised using the exchange's adjusted previous close (adjustments above 2%); ordinary dividends are not, so returns are **price returns**, and the benchmark is an equal-weight portfolio of members, not the official float-weighted total-return Nifty 50.

## Keeping it current, and testing any stock

The engine uses daily bars, so end-of-day NSE files are all it needs; there is no live feed and no order placement. To bring the data up to today, with no dates to edit:

```bash
./update.sh            # macOS/Linux      (Windows: double-click update.bat)
```

It downloads only the missing days up to the last completed weekday, rebuilds `data/real/prices.csv` and `report.txt`, and **warns if the Nifty 50 membership list is out of date**. NSE reconstitutes the index about every March and September, and the list in `data/` must be extended by hand (add the new rows to `nifty50_changes_raw.csv` and update `nifty50_current.csv`); without that, Nifty 50 results after the newest change on file quietly use an outdated index. Holiday markers for the last week are re-checked on every run, because a missing file for a very recent day can mean "not published yet".

To test your own stocks, copy `my_stocks.example.txt` to `my_stocks.txt`, list NSE tickers one per line, run the update, then:

```bash
cd python
python scripts/quick_backtest.py --prices ../data/real/prices_custom.csv --strategy momentum --k 3 --start 2016-01-01
python scripts/quick_backtest.py --prices ../data/real/prices.csv --strategy low_vol --window 63 --k 15      # the Nifty 50 universe
```

It prints the strategy beside an equal-weight benchmark of the same universe, with the Indian cost schedule applied: CAGR, Sharpe with a bootstrap interval, max drawdown, alpha/beta, turnover and cost drag. Two caveats are printed too. A hand-picked list is chosen with hindsight, so it **suffers survivorship bias** and the results are optimistic. A ticker change (a renamed company) appears as two separate symbols, because history is not stitched across renames.

## Layout

```
python/backtester/   membership.py costs.py market.py synthetic.py engine.py strategies.py
                     walkforward.py metrics.py bhavcopy.py
python/scripts/      make_results.py make_figures.py make_crosscheck.py mutation_check.py
                     fetch_bhavcopy.py build_real_dataset.py update_data.py quick_backtest.py
python/tests/        98 tests
data/                nifty50_changes_raw.csv nifty50_current.csv nifty50_symbols.csv
update.sh update.bat one-command data refresh (+ my_stocks.example.txt)
web/                 dashboard (static; results precomputed) + 10 JS tests
```

```bash
cd python && pip install -e ".[dev]" && pytest          # 98 tests
python scripts/mutation_check.py                        # 24 deliberately broken versions, all must be caught
cd ../web && npm test && npm run serve                  # JS tests, then open http://localhost:8080
```

## Limitations

- Results here are simulated. A strategy that works in a simulator tells you the engine works, nothing about India.
- Membership dates for 18 of 54 changes are inferred; wrong dates cannot be detected by the self-check.
- Fractional shares, no taxes, constant cost schedule, price returns only, equal-weight benchmark.
- Delisted or merged stocks are sold at their last traded price, which is optimistic for real delistings.
- The participation cap and impact model mean results depend on the ₹1 crore starting capital; larger books face more impact.
- Not investment advice.

Sources: Zerodha charges page; NSE "SEBI turnover fees, STT and other levies"; NSE circular NSE/FA/73061; Wikipedia, "NIFTY 50" (index-change table); Bailey and López de Prado, "The Deflated Sharpe Ratio" (2014).
