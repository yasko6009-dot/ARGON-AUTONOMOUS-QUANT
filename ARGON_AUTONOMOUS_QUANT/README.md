# ARGON Autonomous Quant

This is a new, paper-only workspace. Existing ARGON projects, the DreamCoder
container, checkpoints, academic catalog, and Julia projects are left in place.
The runner consumes only current OKX public feeds; it does not download market
history, use credentials, or send exchange orders.

## Run

```bash
cd ~/ARGON_AUTONOMOUS_QUANT
bash run.sh
```

`run.sh` creates this workspace's virtual environment and installs its declared
dependencies. It then starts the live feed, Julia worker, and DreamCoder
container. The Julia environment defaults to the existing `~/ARGON_JULIA`
project; DreamCoder defaults to the existing V5 Apptainer image, source tree,
and last Direct Live V2 checkpoint. Set `JULIA_PROJECT`,
`DREAMCODER_IMAGE`, `DREAMCODER_SOURCE`, or `ARGON_LEGACY_RUN` to override those
paths. A new copy of the previous checkpoint is stored under `state/`; the
original is never modified.

The public WebSocket subscribes to `books5` and `trades` for live linear
USDT-settled swaps. Sampled order-book and trade features include top-level
queue imbalance, weighted midprice/microprice, returns, volatility, top-level
order-flow imbalance, and signed trade volume. Funding rates and the next
funding boundary are fetched from OKX public endpoints; missing or stale data
prevents a sample or paper entry that needs it. Features are computed as soon
as quotes arrive. Return features become usable as their own rolling
observations accrue; there is no timed historical-data or pretraining phase.

## Engine hand-off

1. DreamCoder enumerates its native typed DSL and periodically runs its
   Wake–Sleep/recognition/Helmholtz learning loop on labels whose 300-second
   outcomes have already matured. The prior neural checkpoint is copied into
   this workspace and restored by the existing DreamCoder implementation.
   Discovered programs and Julia-translated arithmetic expressions enter the
   persistent DSL library.
2. cvc5 accepts only the bounded arithmetic DSL implemented here. It checks
   that a program is nonzero and odd in its signed inputs, and that its output
   stays within the configured signal bound for bounded feature inputs.
   Directionless-only and asymmetric programs are rejected. This is a
   mathematical safety check, not evidence of predictive or financial value.
3. Julia evaluates the verified candidates in parallel, optimizes a signal
   threshold using older matured labels, and tests that threshold on a later
   temporal block. Candidate selection requires positive base/stress results,
   multiple symbols and hourly blocks, plus a Holm-corrected one-sided sign
   test across hourly validation returns. Sampling is at least one full
   horizon apart per symbol, avoiding overlapping outcome labels. The
   independent live paper forward test starts only after promotion. Julia
   also runs bounded symbolic regression on matured directional returns;
   translated equations are sent back to DreamCoder and through cvc5 before
   they can be considered.

Until a learned candidate passes the selection gates, a fixed
microprice-direction pilot can run as an explicitly **unvalidated** paper arm.
The pilot is not reported as an independent successful strategy. Adaptive
models are locked for the configured interval; each model's forward ledger is
reported separately rather than pooled with other model-selection periods.

## Paper fills and costs

The default is 100 USDT target notional, at most three open positions, and a
300-second horizon. Entries and exits walk the live five-level book and are
rejected if the full paper quantity cannot be filled. A position closes on the
first fresh quote at or after its horizon; delayed exits remain visible in the
ledger.

Net P&L is calculated once as mid-to-mid gross P&L minus executable
bid/ask/depth shortfall, taker fees, base slippage, and any funding payment at
an observed funding boundary. Stress P&L subtracts an additional configurable
stress-slippage amount. The default 5 bps/side fee and 2/4 bps/side slippage
are conservative research assumptions, not account-specific OKX fee quotes.
Funding is not estimated as a constant reserve. The report keeps gross,
execution shortfall, fees, slippage, funding, base net, and stress net
separate.

The engine writes timestamped `runs/*/summary.json`, closed trades and
completed forward labels as JSONL, plus `state/current_status.json`,
`state/verified_programs.json`, the learned DSL library and DreamCoder
checkpoint. Matured labels, closed paper trades, the active strategy, and open
paper positions survive orderly restarts. `Ctrl+C` stops the feed and workers
cleanly. The success flag stays false until a single promoted strategy
independently has at least 300 closed forward trades, positive base and stress
P&L, stress profit factor above 1.3, positive results after removing its best
trade and best market, positive stress P&L in at least three volatility
regimes, and a Holm-adjusted sign-test p-value over at least ten hourly blocks.
Maximum drawdown must also remain below 10% of the configured maximum paper
notional; that is an explicit research gate, not a live-account risk guarantee.

## Academic provenance and limits

The local Mathematical Compiler catalog was inspected; it currently has no
source record titled for Stoikov microprice, Gould–Bonart queue imbalance, or
Cont–Cucuringu–Zhang OFI. The implementation therefore records the precise
features it does compute and does not claim to implement Stoikov's fitted
4×4/10×2 transition models or the paper's integrated multi-level OFI:

- Gould & Bonart, *Queue Imbalance as a One-Tick-Ahead Price Predictor in a
  Limit Order Book*, arXiv:1512.03492. The top-level queue imbalance feature is
  `I = (q_bid - q_ask) / (q_bid + q_ask)`; the paper fits and evaluates its own
  logistic classifiers, which this project does not reproduce.
- Cont, Cucuringu & Zhang, *Cross-Impact of Order Flow Imbalance in Equity
  Markets*, arXiv:2112.13213. The live feature is the top-level order-book
  event imbalance; the paper's multi-level integration and cross-asset
  forecasting procedures are not claimed here.
- Stoikov, *The Micro-Price: A High Frequency Estimator of Future Prices*,
  SSRN 2970694. The present code's queue-weighted midprice is only the
  top-of-book weighted-mid feature; it is not Stoikov's estimated
  Markov-transition microprice.

These features are research inputs, not assumed profitable signals. No
profitability, significance, or OKX execution claim is made until the stated
independent live paper criteria are actually met. This implementation is an
initial integrated research engine, not yet a complete reproduction of every
requested academic model or a guarantee of net profit.
