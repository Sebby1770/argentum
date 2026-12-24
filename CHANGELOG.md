# Changelog

## 2.0.0 — 2026-12-24

Rough volatility and Bermudan swaptions. No breaking API changes.

### Added
- `models.lgm`: one-factor Hull–White in Hagan's LGM form. `bermudan_swaption`
  rolls back between exercise dates by one exact Gaussian convolution (no time
  stepping) and returns the price, the co-terminal Europeans, the switch value
  and the critical swap rate at each date. `european_swaption` uses Jamshidian.
- `calibrate_hull_white` fits (a, σ) to a swaption grid in normal vol;
  `calibrate_coterminal` reprices every co-terminal European exactly for a given
  mean reversion.
- `models.rough`: rough Bergomi with the Bennedsen–Lunde–Pakkanen hybrid scheme.
  `rbergomi_smile` prices by conditional Monte Carlo on a separate time grid per
  expiry; `atm_skew_term_structure` fits the ATM skew's power law and the Hurst
  exponent it would imply; `calibrate_rbergomi` fits (H, η, ρ) to a chain's short
  end.
- Studio: **Bermudan** page and `/api/bermudan`; optional Rough Bergomi fit and an
  ATM-skew decay metric on the Chain page.
- `engines.montecarlo.mean_and_error`: a mean and its standard error, with
  antithetic pairs handled correctly.

### Fixed
- Standard errors from `gbm_european`, `lsm_american` and the Black–Scholes and
  local-vol rows of `model_risk` treated antithetic pairs as independent, so they
  came out too wide: 1.35× for an at-the-money call, 1.5× for an American put,
  2.1× for a lookback. Prices are unchanged. `lsm_price` and `price_on_paths`
  accept `antithetic=True` for your own mirrored paths.
- `variance_swap_strike` failed on NumPy 1.x, which the package supports from
  1.24. CI now runs the tests on that version too.

## 1.9.0 — 2026-12-04

Stochastic local vol and model-free variance.

### Added
- `engines.slv`: stochastic local volatility — Heston dynamics with the vol of
  variance scaled by a mixing fraction η, and a leverage function calibrated to
  an (e)SSVI surface by the particle method (Guyon & Henry-Labordère), so it
  reprices every vanilla. η = 0 is local vol; raising η moves path-dependent
  prices toward stochastic vol (demo cliquet 4.48 → 5.06 → 5.69).
- `varswap`: `variance_swap_strike` (replication integral over a surface) and
  `vix_style_variance` (CBOE discrete formula on one expiry's quotes).
- `model_risk` prices SLV beside BS, local vol, Heston and Bates (`mixing=`).
- Studio: SLV row and mixing input on Exotics; variance-swap strikes per expiry
  (surface vs quoted strikes) on Chain.

## 1.8.0 — 2026-12-02

Exotics and model risk on a calibrated surface.

### Added
- `models.ssvi.ESSVISurface` / `fit_essvi`: extended SSVI with its own (θ, ρ, ψ)
  per expiry. Parameters are fitted as increments so θ and ψ never fall and
  |Δ(ρψ)| ≤ Δψ (Hendriks–Martini) holds for every iterate; butterfly bounds are
  imposed per slice. It starts from the SSVI fit, so it can only improve: on the
  demo chain RMSE falls from 0.80 to 0.46 vol points (worst 3.8 → 1.9).
- `engines.paths`: `local_vol_paths` (Dupire vol off an (e)SSVI surface),
  `heston_paths` (Andersen QE with optional Bates jumps), `model_paths`, and a
  20M-cell memory cap. Local-vol paths reprice the surface's vanillas within
  0.05 vol points; Heston and Bates paths match COS within 4 standard errors.
- `exotics`: up-and-out call, down-and-in put, arithmetic Asian, floating
  lookback, locally-capped globally-floored cliquet and digital (`ExoticSpec`,
  `payoff`, `price_on_paths`), and `model_risk(chain, spec)`: one exotic under
  Black–Scholes at the strike vol, local vol, Heston and Bates, all calibrated
  to the same chain and all repricing the vanilla.
- Studio **Exotics** page and `/api/exotics`; the Chain page now shows eSSVI
  beside SSVI and draws local vol from eSSVI.

## 1.7.0 — 2026-11-27

From quoted prices to an arbitrage-free surface.

### Added
- `models.ssvi`: Gatheral–Jacquier SSVI surfaces with power-law curvature.
  `fit_ssvi` fits (ρ, η, γ) and the ATM total variances jointly, keeps θ_t
  non-decreasing by construction and imposes η(1+|ρ|) ≤ 2, γ ∈ (0, ½], so
  every fitted surface carries the no-static-arbitrage certificate
  (`no_arbitrage()` also scans g(k) and ∂w/∂t numerically). Dupire local vol in
  closed form (`local_vol`, `local_vol_grid`).
- `chain`: `OptionChain`, `chain_from_rows` / `load_chain` (CSV or JSON; price,
  mid, bid+ask or iv; texp or days; unusable quotes dropped with reasons),
  `check_arbitrage` (bounds, vertical spreads, butterflies, calendars on the
  call-equivalent prices) and `demo_chain()` — a seeded, synthetic Bates chain.
- `calibration.cos.calibrate_model`: fits Black–Scholes, Merton, Variance
  Gamma, NIG, Heston or Bates to a chain on vega-weighted out-of-the-money
  price errors and reports exact implied-vol RMSE. Quotes whose model premium
  is below double precision are counted, not inverted into a fictitious 0 vol.
- `levenberg_marquardt(..., strict=False)` returns the best iterate instead of
  raising.
- Studio **Chain** page and `/api/chain`: load a chain, see the arbitrage scan,
  SSVI certificate, per-expiry smiles (quotes, SSVI, models), local vs implied
  vol, and a fit table ranked by RMSE.
- `argentum chain FILE --spot S [--rate r --div q --models … --json]`.
- `examples/sample_chain.csv` and a downloadable sample in Studio.

## 1.6.0 — 2026-11-22

### Added
- `argentum.models.charfn`: one COS (Fang–Oosterlee) engine for Black–Scholes,
  Merton jumps, Variance Gamma, NIG, Heston and Bates, vectorised over strikes;
  `model_smile` turns any of them into an implied-vol smile.
- `argentum.models.vectorized`: `price_array`, `greeks_array`,
  `implied_vol_array` (safeguarded Newton, `errors="nan"` for bad quotes) and
  `chain` for whole strike × expiry grids.
- `Greeks.theta_per_day`.
- `engines.lsm`: Longstaff–Schwartz American Monte Carlo (Laguerre basis on
  in-the-money paths) reporting the out-of-sample lower bound with its
  standard error, the in-sample estimate and the early-exercise premium;
  `lsm_price` accepts any simulated paths.
- `risk.portfolio`: `monte_carlo_var` (full revaluation under correlated spot
  and implied-vol shocks, with the second-order Greeks estimate alongside),
  `historical_var` and `pnl_explain`.
- `VanillaPosition.underlying` and an `underlying` / `symbol` portfolio column.
- Bjerksund–Stensland 2002 two-step boundary (`version=2002`, default) next to
  the 1993 flat one.
- Studio: Models page, Portfolio VaR panel, LSM mark in the Lab,
  `/api/models` and `/api/risk`.
- CI gates: ruff (bug rules), mypy, coverage floor.

### Fixed
- Bjerksund–Stensland priced American options wrongly: three formula errors
  (φ exponent, κ, trigger carry) put an ATM American put at 6.5535 against a
  tree value of 6.0906. It now reproduces Haug's worked example (5.2704) and
  stays a lower bound within 1.5% of a 2001-step tree.
- `heston_price` was 4.5e-5 off Fang–Oosterlee's reference 5.785155435; it now
  uses the shared engine and matches to nine digits.
- `require_positive` / `require_non_negative` let NaN and infinity through, so
  Studio answered `{"npv": NaN}` (invalid JSON). Inputs are now rejected with a
  400 and the server never emits NaN tokens.
- Theta was documented as per calendar day but is per year; docs corrected and
  the Lab shows theta per day.
- `price()` claimed NumPy array support but rejected arrays; it now broadcasts.
- 11 mypy errors and dead code found by lint.

## 1.5.0 — 2026-08-24

- Added validated CSV/JSON portfolio loading and deterministic text, JSON, and
  CSV scenario reports with normalized inputs, version, engine, and input digest.
- Added Portfolio import/export to Studio.
- Packaged Studio assets inside the wheel so installed deployments work.
- Moved feed configuration to the user's operating-system config directory with
  atomic mode-`0600` writes and redacted secrets.
- Removed wildcard CORS, added Host validation, per-process browser CSRF,
  opt-in origins, disabled-by-default push ingest, request-size/type checks,
  strict response headers, and untrusted-feed DOM sanitisation.
- Added explicit calibration non-convergence diagnostics.
- Added a separate GitHub Pages launch site with transparent support pricing,
  reproducible proof, FAQ schema, privacy/consent controls, custom 404,
  breadcrumbs, social metadata, maker disclosure, and brand-risk notes.
- Version **1.5.0**

## 1.4.0 — 2026-08-24

### Added
- Vendor quote parsers: Polygon, Finnhub, IEX, Alpha Vantage, Yahoo chart, bid/ask mid, CSV
- Feed runtime: retries with backoff, TTL cache, stale-on-failure, per-host circuit breaker
- Watchlist batch (`fetch_quotes` / `GET|POST /api/watch`), probe (`/api/probe`), session tape
- Ingest path so a matching engine can push ticks (`POST /api/ingest`, CORS)
- Venue presets (own_market, Polygon, Finnhub, IEX, Alpha Vantage)
- `argentum quote` CLI; `Book.remap_spots`; `Market.apply_quotes`
- Front: bid/ask, watch board, probe, session tape, richer desk brief

### Changed
- Version **1.4.0**
- Metadata/link-local feed hosts refused; still allows localhost and private venues

## 1.3.0 — 2026-08-23

### Added
- **Market feeds** — demo book, Stooq daily close, or a user’s own HTTP JSON venue (`{symbol}` URL, optional auth header)
- Front page rewritten as a desk brief: what the site is, what it does, how it helps, how to connect a market, a four-step session
- Sample venue `examples/own_market.py` so a matching engine can be faked in one command
- Lab “Pull last print” uses the saved feed and marks ATM on that spot
- `/api/quote`, `/api/feed`, `/api/mark`
- Saved API keys are not replayed as the `••••` placeholder; demo/Stooq saves clear secrets

### Changed
- Version **1.3.0**

## 1.2.0 — 2026-08-23

### Added
- Margrabe exchange, Kirk spread, Geske compound, Rubinstein chooser, forward-start
- One-touch / no-touch, Dupire local vol (Gatheral) from a SABR slice
- Piecewise hazard bootstrap from par CDS quotes
- Book scenario engine (spot / vol / rate shocks)
- Studio pages: Heston, credit, blotter, SABR surface heatmap
- Lab now reports analytic, tree, FD, MC and an American mark; shareable query string
- Command palette (K), PWA, `argentum heston`

### Changed
- Version **1.2.0**

## 1.1.0 — 2026-08-23

### Added
- **Argentum Studio** — local web desk (`python -m argentum studio`) with a front page, vanilla lab, SABR smile, IRS, and bond calculators wired to the real engines
- Lookbacks (Goldman–Sosin–Gatto floating, Conze–Viswanathan fixed)
- Variance-swap fair strike via the Carr–Madan log-contract integral
- Quanto vanillas and escrowed cash dividends
- Reiner–Rubinstein barriers rewritten against the Haug table, with in-out parity tests
- Trading `Book` / `VanillaPosition`, `Market` snapshot, text/HTML tickets
- Switzerland and Canada calendars
- `sabr_smile` grid helper and `argentum smile` CLI
- Lab engine compare: analytic vs Leisen–Reimer

### Changed
- Version **1.1.0**

## 1.0.0 — 2026-08-23

First public release of the Argentum Python derivatives library.

### Time
- ISDA day counts: Act/365F, Act/360, Act/Act ISDA, Act/Act ICMA, Act/Act AFB, 30/360, 30E/360, 30E/360 ISDA, Bus/252
- Calendars: TARGET2, US settlement / NYSE / govt bond, UK, Japan, Australia, joint calendars
- Schedules: forward/backward/IMM generation, stubs, business-day conventions

### Curves
- Log-discount interpolation (linear, cubic, Hyman monotone cubic)
- Dual-curve bootstrap from deposits, FRAs, and par swaps
- Piecewise-constant hazard curves and Black vol surfaces

### Models
- Black–Scholes–Merton with a full greek suite and robust implied vol
- Black-76 and Bachelier (normal)
- CRR and Leisen–Reimer trees; Bjerksund–Stensland 2002 Americans
- SABR (Hagan 2002) lognormal and normal, shifted SABR
- Raw SVI with butterfly test
- Heston COS (Fang–Oosterlee, little Heston trap CF)
- Hull–White 1F zero-bond options
- Geometric and Turnbull–Wakeman Asians; Reiner–Rubinstein barriers

### Engines
- Crank–Nicolson FD with Rannacher startup
- GBM Monte Carlo (Sobol + antithetic) and Heston QE (Andersen)

### Instruments
- Fixed bonds: dirty/clean, YTM, Mac/Mod duration, convexity, Z-spread
- Vanilla IRS with dual-curve NPV, par, DV01
- Caps/floors, European swaptions (Black / Bachelier / SABR)
- ISDA-style CDS (protection, risky PV01, par, upfront)
- FX Garman–Kohlhagen vanillas

### Risk & calibration
- Parallel DV01, key-rate buckets, parametric/historical VaR
- Levenberg–Marquardt calibration of SABR, SVI, Heston

### Tooling
- `argentum` CLI, typed package, pytest suite, GitHub Actions CI
