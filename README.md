# Argentum

A typed derivatives pricing and portfolio-risk library in Python, with a local Studio desk.

Argentum is for research, teaching, and desk prototyping when QuantLib is too
heavy to install and a notebook full of Black–Scholes one-liners is not
enough. It is typed, tested against published identities, dual-curve native,
and has no dependency except NumPy.

```python
from argentum import OptionType, price, greeks, implied_vol

npv = price(100, 100, 0.05, 0.0, 0.20, 1.0, OptionType.CALL)
# 10.45058357
g = greeks(100, 100, 0.05, 0.0, 0.20, 1.0, OptionType.CALL)
vol = implied_vol(npv, 100, 100, 0.05, 0.0, 1.0)  # 0.20
```

## Why this exists

Most Python “pricing” code is a Black–Scholes function and a dream. A desk
library has to get the boring things right: TARGET2 holidays, 30E/360 ISDA
on a February termination, log-discount interpolation so instantaneous
forwards stay piecewise constant, OIS discounting of a Libor projection,
implied vol that does not explode at 1e-8 time value, and a CDS that
accrues on default.

Argentum implements those, then the models desks actually run: SABR,
SVI, Heston (COS), Hull–White 1F, Bachelier, trees, finite difference,
and QMC.

## Install

```bash
pip install -e ".[dev]"
```

Python 3.10+. The only runtime dependency is `numpy>=1.24`.

```bash
pytest -q
argentum vanilla --spot 100 --strike 100 --rate 0.05 --vol 0.2 --texp 1
argentum studio --port 8787
```

Open [http://127.0.0.1:8787](http://127.0.0.1:8787). The front page is the desk
brief: what the site is, what it does, how it helps, and a panel to **connect
your market-data endpoint**. Sources:

- **Demo book** — offline, deterministic last / bid / ask (no network)
- **Stooq** — public daily close
- **Your venue** — `GET` JSON (or CSV). `spot` / `last` / `price` / `close`,
  Polygon `results.p`, Finnhub `c`, IEX `latestPrice`, Yahoo chart, or a
  bid/ask mid. `{symbol}` in the URL, `{key}` for a token. Optional auth
  header. Localhost is welcome; cloud metadata hosts are not.
- **Push** — authenticated `POST /api/ingest` from a matching engine.

The adapter retries, caches a few seconds, and will serve a stale print if
the venue blinks — it will not invent a number. Probe, watchlist, session tape
are on Front.

```bash
python3 examples/own_market.py --port 8791 --no-auth
argentum quote AAPL --source http --url http://127.0.0.1:8791/quote/{symbol}
# Studio → Market → Your venue
# URL: http://127.0.0.1:8791/quote/{symbol}
```

The lab then marks options on that last print. Press `K` for the jump palette.

### A reproducible portfolio report

Keep a small vanilla book in UTF-8 CSV or JSON and export normalized inputs,
the Argentum version, input digest, aggregate Greeks, tag groups, and a
deterministic scenario ladder:

```bash
argentum portfolio examples/sample_portfolio.csv --format text
argentum portfolio examples/sample_portfolio.csv --format json --output risk-report.json
```

Studio's Portfolio page can load the same file locally and export the JSON
report. Required fields are `spot`, `strike`, `vol`, and `texp`; optional fields
are `tag`, `quantity` (or `qty`), `rate`, `div`, and `type`.

### Local security defaults

Studio binds to `127.0.0.1`, validates the Host header, denies cross-site
browser traffic, and requires a per-process session token for feed operations.
Feed configuration lives in the current user's operating-system config
directory, not the checkout or installed package, and is written with mode
`0600` where the platform supports it.

Push ingest is disabled unless you configure a token:

```bash
ARGENTUM_INGEST_TOKEN='replace-with-a-long-random-token' argentum studio
curl -H 'Content-Type: application/json' \
  -H 'X-Argentum-Ingest-Token: replace-with-a-long-random-token' \
  -d '{"symbol":"AAPL","last":227.14}' http://127.0.0.1:8787/api/ingest
```

For a disposable loopback-only demonstration, the explicit
`--allow-unauthenticated-ingest` flag restores tokenless push. Cross-origin
browser access and additional Host names remain opt-in.

## What you can price

| Book | Instruments | Engines |
|------|-------------|---------|
| Equity / FX / commodity | European vanilla, digital, barrier, lookback, geometric & arithmetic Asian, American, quanto, Geske, Margrabe, Kirk, chooser, forward-start, one-touch | BSM analytics, CRR / Leisen–Reimer, Bjerksund–Stensland 2002, Crank–Nicolson, Sobol MC |
| Rates | Deposits, FRAs, vanilla IRS (dual curve), caps/floors, European swaptions | Log-discount bootstrap, Black-76, Bachelier, SABR |
| Credit | CDS (protection, risky PV01, par, SNAC-style upfront) | Piecewise-constant hazard |
| Bonds | Fixed, zero; dirty/clean, YTM, Mac/Mod duration, convexity, Z-spread | Discount curve + analytic YTM |
| Vol | Sticky-strike surface, SABR smile, raw SVI, SSVI / eSSVI, Heston, stochastic local vol, rough Bergomi | Hagan 2002, Gatheral, Fang–Oosterlee COS, particle method, hybrid scheme + conditional MC |
| IR exotics | European ZBO and Bermudan swaptions under Hull–White 1F | Jamshidian, exact Gaussian rollback (LGM) |

## Design rules

1. **No silent NaNs.** Domain errors raise `InputError` / `CurveError` / `ConvergenceError`.
2. **Evaluation date is an argument**, never a process-global.
3. **Discounting and forecasting are separate curves.** Single-curve is `discount is forecast`.
4. **Greeks are analytic where the model is analytic.** Vega is per 1.0 of volatility, not per vol-point. Theta is per year (`-∂V/∂T`); `Greeks.theta_per_day` is the one-day decay (`/365`).
5. **Day counts follow the 2006 ISDA Definitions.** Act/Act ICMA requires a reference period.
6. **Implied vol is a round-trip.** `iv(price(σ)) = σ` to `1e-10` on a wide moneyness grid.

## A rates book in thirty lines

```python
from argentum import (
    Date, TARGET, DepositQuote, SwapQuote, bootstrap_yield_curve,
    InterestRateSwap, YieldCurve,
)

as_of = Date(2026, 8, 24)
proj = bootstrap_yield_curve(
    as_of,
    deposits=[DepositQuote("3M", 0.032), DepositQuote("6M", 0.033)],
    swaps=[SwapQuote("2Y", 0.035), SwapQuote("5Y", 0.037), SwapQuote("10Y", 0.039)],
    calendar=TARGET(),
)
ois = YieldCurve.flat(as_of, 0.031)          # discounting
swap = InterestRateSwap.vanilla(as_of, "5Y", 0.037, notional=10_000_000)
print(swap.par_rate(proj, ois), swap.npv(proj, ois), swap.dv01(proj, ois))
```

## A vol book

```python
from argentum.models.sabr import sabr_implied_vol
from argentum.models.heston import HestonParams, heston_price
from argentum.models.svi import svi_from_atm
from argentum.types import OptionType

vol = sabr_implied_vol(forward=0.03, strike=0.025, texp=5.0,
                       alpha=0.04, beta=0.5, rho=-0.3, nu=0.5)
svi = svi_from_atm(0.20, texp=1.0)
assert svi.butterfly_ok()

params = HestonParams(kappa=1.5, theta=0.04, sigma=0.4, rho=-0.5, v0=0.04)
print(heston_price(100, 100, 0.01, 0.0, 1.0, params, OptionType.CALL))
```

## Whole chains, jump models, American Monte Carlo, book VaR

```python
import numpy as np
from argentum.models import chain, implied_vol_array, cos_price, model_smile
from argentum.models import HestonCF, MertonJumpCF, VarianceGammaCF, NIGCF, BatesCF
from argentum.engines import lsm_american
from argentum.risk import monte_carlo_var, historical_var, pnl_explain

# 1. A strike × expiry grid in one call; implied vols for 2,000 quotes at once.
grid = chain(100.0, strikes=np.linspace(60, 140, 41), expiries=[0.25, 0.5, 1.0],
             rate=0.03, div=0.01, vol=0.22)
vols = implied_vol_array(grid["price"], 100.0, grid["strike"], 0.03, 0.01,
                         grid["texp"], errors="nan")   # a stale quote -> NaN, not a crash

# 2. One COS engine, six models, vectorised over strikes.
heston = HestonCF(kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711, v0=0.0175)
cos_price(heston, 100, 100, 0.0, 0.0, 1.0)          # 5.785155434 (Fang–Oosterlee: 5.785155435)
smile = model_smile(MertonJumpCF(0.15, 0.5, -0.1, 0.15), 100, [80, 100, 120], 0.03, 0.0, 0.5)

# 3. Longstaff–Schwartz with an honest, out-of-sample (lower-bound) estimate.
res = lsm_american(36, 40, 0.06, 0.0, 0.2, 1.0, "put")
res.npv, res.std_error, res.in_sample, res.early_exercise_premium

# 4. Full-revaluation VaR / ES, and P&L attribution between two marks.
risk = monte_carlo_var(book, alpha=0.99, horizon_days=10)   # var, es, var_taylor, histogram
```

| Model | Characteristic function | Checked against |
|-------|------------------------|-----------------|
| Black–Scholes | GBM | the closed form, to 1e-11 |
| Merton (1976) | log-normal jumps | the Poisson series of BS prices, to 1e-10 |
| Variance Gamma | Madan–Carr–Chang | Fang–Oosterlee reference 19.099354724 |
| NIG | Barndorff-Nielsen | seeded Monte Carlo, within 4 SE |
| Heston (1993) | little-trap form | Fang–Oosterlee reference 5.785155435 |
| Bates (1996) | Heston × Merton jumps | Heston when λ = 0; martingale + parity |

Book risk groups positions into underlyings by the optional `underlying`
column (or `symbol`); positions with no underlying are grouped by spot
level. Tags stay strategy labels.

Studio has a **Models** page (six smiles on one strip), a **VaR** panel on
Portfolio (histogram with the VaR cut and the Greeks-only estimate beside
it) and an LSM mark in the Lab.

## From quotes to a surface

```python
from argentum.chain import load_chain, check_arbitrage
from argentum.models.ssvi import fit_ssvi
from argentum.calibration.cos import calibrate_model

chain = load_chain("examples/sample_chain.csv", spot=100, rate=0.03, div=0.01)
check_arbitrage(chain)["arbitrage_free"]           # bounds, verticals, butterflies, calendars

surface = fit_ssvi(chain.log_moneyness, chain.texp, chain.iv)
surface.no_arbitrage()["arbitrage_free"]           # True by construction (Gatheral–Jacquier)
surface.local_vol(k=-0.2, t=0.5)                   # Dupire local vol, closed form

fit = calibrate_model(chain, "bates")              # or heston, merton, variance_gamma, nig, black_scholes
fit.params, fit.rmse_vol                           # exact implied-vol RMSE
```

On the bundled synthetic chain (Bates prices plus 0.2 vol-point noise),
Bates recovers its generating parameters at the noise level (0.19 vp RMSE),
Heston misses the short-dated put wing (1.3 vp), the pure-jump models land
at 3–4 vp, flat Black–Scholes at 8 vp, and SSVI's three-parameter shape at
0.8 vp. The same report from the shell:

```bash
argentum chain examples/sample_chain.csv --spot 100 --rate 0.03 --div 0.01 --models heston,bates
```

Studio's **Chain** page does it with charts: quotes as dots, SSVI and model
smiles per expiry, local vs implied vol, and the arbitrage scan.

## Exotics and model risk

```python
from argentum.chain import demo_chain
from argentum.exotics import ExoticSpec, model_risk

report = model_risk(demo_chain(), ExoticSpec("up_and_out_call", texp=1.0, strike=100, barrier=125))
[(row["label"], round(row["price"], 3)) for row in report["rows"]]
```

Every model is calibrated to the same chain and reprices the vanilla with
the exotic's strike and expiry; the exotic is where they part ways. On the
bundled chain (one year, strike 100, 20,000 paths):

| Exotic | BS at strike vol | Local vol (eSSVI) | Heston | Bates | Spread |
|--------|-----------------:|------------------:|-------:|------:|-------:|
| Up-and-out call, barrier 125 | 2.81 | 5.05 | 5.34 | 5.56 | 53% |
| Cliquet, 12 × ±3%, floor 0 | 3.52 | 4.49 | 5.86 | 5.94 | 47% |
| Digital call | 0.50 | 0.59 | 0.59 | 0.58 | 16% |
| Arithmetic Asian call | 4.39 | 4.29 | 4.31 | 4.29 | 2% |

Stochastic local vol sits between them by design: it reprices the same
smile, and its mixing fraction η slides path-dependent prices from local vol
(η = 0) toward stochastic vol (the cliquet goes 4.48 → 5.06 → 5.69 for
η = 0, ½, 1). Variance-swap strikes come straight from the smile:

```python
from argentum.varswap import variance_swap_strike
from argentum.models.ssvi import fit_essvi

chain = demo_chain()
surface = fit_essvi(chain.log_moneyness, chain.texp, chain.iv)
variance_swap_strike(surface, 1.0)["vol"]   # 0.185 vs 0.167 ATM: the skew's convexity premium
```

The directions are the textbook ones: with a negative skew, flat vol
overstates knock-outs and understates digitals, and local vol's flattening
forward skew undervalues the cliquet relative to stochastic vol. Studio's
**Exotics** page draws the same table with error bars.

## Bermudan swaptions

```python
import math
from argentum.models.lgm import bermudan_swaption, calibrate_coterminal, forward_swap

df = lambda t: math.exp(-0.035 * t)
dates = [1, 2, 3, 4, 5, 6, 7, 8, 9]                      # exercise yearly into a swap ending at 10y
strike = forward_swap(df, 1, 10)[0]
model = calibrate_coterminal(df, dates, 10, strike, [0.0100] * 9, mean_reversion=0.03)
deal = bermudan_swaption(model, df, dates, 10, strike)
deal["price"], deal["best_european"], deal["switch_value"], deal["boundary"][0]["critical_rate"]
```

The model reprices all nine co-terminal Europeans exactly, so what is left,
the switch value, depends only on mean reversion. Prices agree with
Longstaff–Schwartz (0.00 ± 0.08 bp over eight seeds) and with the library's
separate zero-bond option formula to rounding error. Single curve, regular
periods in year fractions.

## Rough volatility

```python
from argentum.chain import demo_chain
from argentum.models.rough import atm_skew_term_structure, calibrate_rbergomi
from argentum.models.ssvi import fit_essvi

chain = demo_chain()
surface = fit_essvi(chain.log_moneyness, chain.texp, chain.iv)
atm_skew_term_structure(surface, [0.08, 0.25, 0.5])["implied_hurst"]
rough = calibrate_rbergomi(chain, surface, max_texp=0.6)      # H, eta, rho by Monte Carlo
```

Rough Bergomi makes the short-dated skew grow like T^(H−½). Smiles are priced
by conditional Monte Carlo, with a separate time grid for each expiry: rough
paths converge slowly in the step, and ten steps leave a one-month smile up to
a vol point out. Fitted to a chain the model generated, calibration recovers
H = 0.1 to within 0.01 and ρ = −0.85 to within 0.06.

The bundled chain comes from a *jump* model, and there rough Bergomi is not the
best fit: 0.5 vol points on the 25 short-end quotes it uses, against 0.3 for
Heston and 0.2 for Bates calibrated to the same quotes. It skips quotes more
than three standard deviations from the forward, where too few simulated paths
land to fit them reliably, and reports how many.

`implied_hurst` is the H a rough model would need to match the skew. It is not
evidence of rough volatility: the bundled chain has none and still reads 0.06.

## CLI

```text
argentum vanilla --spot 100 --strike 100 --rate 0.05 --vol 0.2 --texp 1
argentum iv --price 10.45058357 --spot 100 --strike 100 --rate 0.05 --texp 1
argentum bond --coupon 0.06 --ytm 0.05 --as-of 2016-08-15 --maturity 2026-08-15
argentum swap --as-of 2026-08-24 --tenor 5Y --rate 0.04 --curve 0.04
argentum heston --spot 100 --strike 100 --texp 1
argentum quote AAPL
argentum portfolio examples/sample_portfolio.csv --format json
argentum chain examples/sample_chain.csv --spot 100 --rate 0.03 --div 0.01
argentum studio --port 8787
```

## Layout

```text
src/argentum/
  time/             Date, Period, calendars, ISDA day counts, schedules
  math/             N(x), solvers, interpolation, Sobol, Thomas, quadrature
  termstructures/   yield curve, bootstrap, vol surface, hazard
  models/           BSM (+ vectorised chains), Black, Bachelier, SABR, SVI, SSVI, rough Bergomi, LGM, COS engine
                    (Heston, Bates, Merton, VG, NIG), HW, trees, BS 1993/2002, exotics
  engines/          finite difference, Monte Carlo, Longstaff–Schwartz, local-vol / SLV / Heston / Bates paths
  instruments/      bond, swap, option, cap/floor, swaption, CDS, FX
  risk/             DV01, key-rate buckets, MC / historical VaR-ES, P&L explain
  calibration/      Levenberg–Marquardt; SABR / SVI fits; COS model calibration to chains
  feeds.py          demo, Stooq, vendor JSON, cache, circuit, ingest
  portfolio.py      validated CSV/JSON books and reproducible risk reports
  chain.py          option chains: load, implied vols, static-arbitrage scan
  exotics.py        barrier / Asian / lookback / cliquet / digital payoffs and model_risk
  varswap.py        model-free variance-swap strikes (surface integral, VIX-style)
  studio.py         local desk (Front, lab, smile, models, chain, exotics, Bermudan, book + VaR, watch, tape)
  static/           packaged Studio HTML, CSS, JavaScript, and media
```

## Accuracy notes

- ATM Black–Scholes (`S=K=100`, `r=5%`, `σ=20%`, `T=1`) prices at
  `10.450583572185565`, matching the closed form with `d1=0.35`, `d2=0.15`.
- Day-count tests include the ISDA 2003-11-01 / 2004-05-01 Act/Act split.
- Easter is the Anonymous Gregorian algorithm (2026-04-05, 2024-03-31).
- Heston uses the *little Heston trap* characteristic function so the
  complex logarithm stays on the principal branch.
- Finite difference uses Rannacher startup (two fully implicit steps) to
  kill the strike discontinuity before Crank–Nicolson.

Outputs are estimates for research, teaching, and desk prototyping. Argentum
is not a broker, data provider, validated risk system, investment advice, or a
substitute for an independent model-risk framework. Read `docs/THEORY.md`
before putting a formula into production.

## Optional setup and support

The MIT core remains free. Proposed paid setup and implementation-support
offers are documented on the [public project site](https://sebby1770.github.io/argentum/pricing.html).
Every engagement is subject to availability, a written scope, and an agreed
quote; the repository itself contains no payment or secret-gated features.

## License

MIT
