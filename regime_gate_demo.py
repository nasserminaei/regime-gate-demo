"""
Regime gate demo: deciding when NOT to trade.

A small, self-contained example on synthetic data. It is not a trading system
and it is not the code behind any of my research results.

The idea
--------
A trend-following signal makes money when the market trends and loses it when
the market chops sideways. The signal can't tell the difference on its own.
So we put a separate "gate" in front of it:

  1. Describe recent market behaviour with two features:
       - efficiency: how far price travelled compared with how much it moved
         about (1 = straight line, 0 = going nowhere)
       - volatility: standard deviation of recent returns
  2. Group past bars into k states with K-Means.
  3. After every refit, name the tradeable state with a fixed rule:
     the cluster whose centroid has the highest efficiency.
     (K-Means labels are arbitrary and change from fit to fit, so the rule
     has to be applied every time.)
  4. Only let the signal trade while the last completed bar sits in that state.

Good practice built in
----------------------
  - walk-forward: each fit only sees bars that had already closed
  - the gate classifies the last completed bar, never the one still forming
  - fail-closed: no trading until the first model has been trained
  - one configuration, no tuning per series

Because the data is synthetic we know the true regime of every bar, so we can
check how well the gate recognises it. Real markets are much messier.

A lower drawdown on its own proves little, because any gate that trades less
will usually draw down less. So the script also compares the gate with random
"placebo" gates that are open for the same share of time.

Run:  python regime_gate_demo.py                   (one seed, saves the chart)
      python regime_gate_demo.py --seeds 50        (robustness over many seeds)
      python regime_gate_demo.py --seeds 50 --hard (regimes much harder to tell apart)
      python regime_gate_demo.py --summary 50      (both cases, saves the summary chart)

Author: Nasser Minaei. MIT licence.
"""

import argparse
import os

# The K-Means fits here are tiny, and extra threads can slow them down badly.
# These have to be set before NumPy and scikit-learn are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- settings
N_BARS = 6000          # number of synthetic bars
P_STAY = 0.995         # chance a regime continues to the next bar
TREND_DRIFT = 0.0006   # per-bar drift while trending
TREND_VOL = 0.003
CHOP_VOL = 0.006
CHOP_PULL = 0.05       # how hard choppy prices are pulled back to their anchor
FEATURE_WINDOW = 24    # bars used for each feature
TRAIN_WINDOW = 720     # bars in each training window
REFIT_EVERY = 120      # bars between refits
K = 3                  # number of K-Means states
FAST, SLOW = 10, 40    # EMA lengths for the trend signal
COST = 0.0002          # cost per unit of position change


# ---------------------------------------------------------------- data
def make_prices(rng: np.random.Generator) -> pd.DataFrame:
    """Log-price series that switches between trending and choppy regimes."""
    regime = np.zeros(N_BARS, dtype=int)            # 1 = trending, 0 = choppy
    direction = np.zeros(N_BARS)
    state, sign = 1, 1.0
    for t in range(N_BARS):
        if rng.random() > P_STAY:
            state = 1 - state
            sign = rng.choice([-1.0, 1.0])
        regime[t], direction[t] = state, sign

    logp = np.zeros(N_BARS)
    anchor = 0.0
    for t in range(1, N_BARS):
        if regime[t] == 1:
            r = direction[t] * TREND_DRIFT + rng.normal(0, TREND_VOL)
            anchor = logp[t - 1]                     # chop starts where the trend stopped
        else:
            r = -CHOP_PULL * (logp[t - 1] - anchor) + rng.normal(0, CHOP_VOL)
        logp[t] = logp[t - 1] + r

    return pd.DataFrame({"close": 100 * np.exp(logp), "true_trending": regime})


# ---------------------------------------------------------------- features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    logp = np.log(df["close"])
    ret = logp.diff()
    travel = (logp - logp.shift(FEATURE_WINDOW)).abs()
    path = ret.abs().rolling(FEATURE_WINDOW).sum()
    df["efficiency"] = travel / path
    df["volatility"] = ret.rolling(FEATURE_WINDOW).std()
    df["ret"] = ret.fillna(0.0)
    return df


# ---------------------------------------------------------------- signal
def trend_signal(df: pd.DataFrame) -> pd.Series:
    """+1 when the fast EMA is above the slow one, -1 when below."""
    fast = df["close"].ewm(span=FAST, adjust=False).mean()
    slow = df["close"].ewm(span=SLOW, adjust=False).mean()
    return np.sign(fast - slow).fillna(0.0)


# ---------------------------------------------------------------- gate
def regime_gate(df: pd.DataFrame, seed: int) -> pd.Series:
    """1 = trading allowed for the next bar, 0 = stay out. Walk-forward."""
    feats = df[["efficiency", "volatility"]].to_numpy()
    gate = np.zeros(len(df))                         # fail-closed by default
    model = scaler = None
    tradeable = None

    for t in range(len(df)):
        # refit on bars that have already closed (indices < t)
        if t >= TRAIN_WINDOW + FEATURE_WINDOW and (t - TRAIN_WINDOW) % REFIT_EVERY == 0:
            window = feats[t - TRAIN_WINDOW:t]
            window = window[~np.isnan(window).any(axis=1)]
            scaler = StandardScaler().fit(window)
            model = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(scaler.transform(window))
            # fixed rule, applied after every refit: the most efficient centroid is tradeable
            centroids = scaler.inverse_transform(model.cluster_centers_)
            tradeable = int(np.argmax(centroids[:, 0]))

        if model is None or np.isnan(feats[t]).any():
            continue                                 # not trained yet: stay out
        # feats[t] uses closes up to and including bar t, so it describes the
        # last completed bar when we decide the position held over bar t+1
        state = int(model.predict(scaler.transform(feats[t:t + 1]))[0])
        gate[t] = 1.0 if state == tradeable else 0.0

    return pd.Series(gate, index=df.index)


# ---------------------------------------------------------------- backtest
def run(position: pd.Series, ret: pd.Series) -> pd.DataFrame:
    """Position decided at the close of bar t earns the return of bar t+1."""
    held = position.shift(1).fillna(0.0)
    costs = position.diff().abs().fillna(0.0).shift(1).fillna(0.0) * COST
    pnl = held * ret - costs
    equity = np.exp(pnl.cumsum())
    return pd.DataFrame({"pnl": pnl, "equity": equity, "held": held})


def rebase(res: pd.DataFrame) -> pd.DataFrame:
    """Start the equity curve at 1 at the beginning of the compared period."""
    res = res.copy()
    res["equity"] = np.exp(res["pnl"].cumsum())
    return res


def stats(res: pd.DataFrame) -> dict:
    eq = res["equity"]
    dd = (eq / eq.cummax() - 1).min()
    pnl = res["pnl"]
    sharpe = pnl.mean() / pnl.std() * np.sqrt(len(pnl)) if pnl.std() > 0 else 0.0
    return {
        "return_%": 100 * (eq.iloc[-1] - 1),
        "max_drawdown_%": 100 * dd,
        "sharpe_full_sample": sharpe,
        "time_in_market_%": 100 * (res["held"] != 0).mean(),
    }


def random_gate(gate: pd.Series, rng: np.random.Generator, block: int = FEATURE_WINDOW) -> pd.Series:
    """Placebo: same share of open time, opened in random blocks instead of by regime."""
    n_blocks = int(np.ceil(len(gate) / block))
    share = gate.mean()
    blocks = (rng.random(n_blocks) < share).astype(float)
    return pd.Series(np.repeat(blocks, block)[:len(gate)], index=gate.index)


def simulate(seed: int):
    rng = np.random.default_rng(seed)
    df = add_features(make_prices(rng))
    signal = trend_signal(df)
    gate = regime_gate(df, seed)
    live = df.index >= TRAIN_WINDOW + FEATURE_WINDOW   # compare only after the gate could exist

    always = rebase(run(signal, df["ret"])[live])
    gated = rebase(run(signal * gate, df["ret"])[live])

    # placebo gates with the same exposure as the real gate (over the live period)
    placebo_sharpes = []
    for _ in range(20):
        pg = pd.Series(0.0, index=df.index)
        pg[live] = random_gate(gate[live], rng).to_numpy()
        placebo_sharpes.append(stats(rebase(run(signal * pg, df["ret"])[live]))["sharpe_full_sample"])

    truth = df["true_trending"][live]
    g = gate[live]
    recognition = {
        "open_bars_truly_trending_%": 100 * truth[g == 1].mean(),
        "choppy_bars_blocked_%": 100 * (1 - g[truth == 0]).mean(),
        "placebo_sharpe_median": float(np.median(placebo_sharpes)),
    }
    return df, signal, gate, always, gated, recognition


# ---------------------------------------------------------------- chart
def plot(df, gate, always, gated, path="images/regime_gate_demo.png"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blue, grey, shade = "#1f6fb2", "#9a9a9a", "#ececec"
    idx = always.index
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.25, 1]})
    fig.patch.set_facecolor("white")

    chop = (df.loc[idx, "true_trending"] == 0).to_numpy()
    ax1.fill_between(idx, 0, 1, where=chop, transform=ax1.get_xaxis_transform(),
                     color=shade, step="mid", label="true regime: choppy")
    ax1.plot(idx, df.loc[idx, "close"], color="#333333", lw=0.8, label="synthetic price")
    open_ = gate.loc[idx] == 1
    ax1.scatter(idx[open_], df.loc[idx, "close"][open_], s=2, color=blue,
                label="gate open (trading allowed)", zorder=3)
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left", fontsize=8, frameon=False)
    ax1.set_title("Same trend signal, with and without a regime gate (synthetic data)",
                  fontsize=12, loc="left", fontweight="bold")

    ax2.plot(idx, always["equity"], color=grey, lw=1.4, label="signal always on")
    ax2.plot(idx, gated["equity"], color=blue, lw=1.6, label="signal + regime gate")
    ax2.set_ylabel("Growth of 1")
    ax2.set_xlabel("Bar")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)

    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)

    fig.text(0.01, 0.005,
             "Toy example on synthetic data where the true regimes are known. Not a trading system. "
             "github.com/nasserminaei/regime-gate-demo",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=160)
    return path


def set_regimes(hard: bool):
    """Easy regimes (default) or regimes that are much harder to tell apart."""
    global CHOP_VOL, CHOP_PULL, TREND_DRIFT
    if hard:
        CHOP_VOL, CHOP_PULL, TREND_DRIFT = 0.0035, 0.01, 0.0003
    else:
        CHOP_VOL, CHOP_PULL, TREND_DRIFT = 0.006, 0.05, 0.0006


def run_seeds(n: int, verbose: bool = True) -> dict:
    rows = []
    for s in range(n):
        _, _, _, always, gated, rec = simulate(s)
        a, g = stats(always), stats(gated)
        rows.append({"seed": s,
                     "dd_always": a["max_drawdown_%"], "dd_gated": g["max_drawdown_%"],
                     "sharpe_always": a["sharpe_full_sample"], "sharpe_gated": g["sharpe_full_sample"],
                     **rec})
    out = pd.DataFrame(rows)
    counts = {
        "dd_smaller": int((out.dd_gated > out.dd_always).sum()),
        "sharpe_higher": int((out.sharpe_gated > out.sharpe_always).sum()),
        "beats_random": int((out.sharpe_gated > out.placebo_sharpe_median).sum()),
        "n": len(out),
    }
    if verbose:
        print(out.round(2).to_string(index=False))
        print(f"\nGated drawdown smaller in {counts['dd_smaller']} of {n} seeds")
        print(f"Gated Sharpe higher in   {counts['sharpe_higher']} of {n} seeds")
        print(f"Gated Sharpe beats a random gate with the same exposure in {counts['beats_random']} of {n} seeds")
        print(f"Median share of open bars that were truly trending: {out['open_bars_truly_trending_%'].median():.0f}%")
        print(f"Median share of choppy bars blocked:               {out['choppy_bars_blocked_%'].median():.0f}%")
    return counts


def plot_summary(easy: dict, hard: dict, path="images/regime_gate_seeds.png"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blue, grey = "#1f6fb2", "#b5b5b5"
    n = easy["n"]
    keys = ["dd_smaller", "sharpe_higher", "beats_random"]
    labels = ["Drawdown smaller\nthan always-on", "Sharpe higher\nthan always-on",
              "Beats a random gate\nwith the same\ntime in market"]
    x, w = np.arange(3), 0.36
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.patch.set_facecolor("white")
    b1 = ax.bar(x - w / 2, [easy[k] for k in keys], w, color=blue, label="Regimes easy to tell apart")
    b2 = ax.bar(x + w / 2, [hard[k] for k in keys], w, color=grey, label="Regimes hard to tell apart")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + n * 0.016, f"{int(r.get_height())}/{n}",
                    ha="center", fontsize=11, fontweight="bold", color="#333333")
    ax.axhline(n / 2, color="#999999", ls="--", lw=0.8)
    ax.text(0.5, n / 2 + n * 0.016, "coin flip", fontsize=8.5, color="#777777", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, n * 1.26)
    ax.set_ylabel(f"Runs out of {n}")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("Lower drawdown isn't proof the gate is choosing well", loc="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.01, f"Same signal and gate, {n} synthetic price series per case. "
             "Toy example, not a trading system. github.com/nasserminaei/regime-gate-demo",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    return path


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seeds", type=int, default=0, help="run this many seeds and summarise")
    ap.add_argument("--hard", action="store_true",
                    help="make the two regimes much harder to tell apart")
    ap.add_argument("--summary", type=int, default=0,
                    help="run this many seeds in both cases and save the summary chart")
    args = ap.parse_args()

    if args.summary:
        set_regimes(hard=False)
        easy = run_seeds(args.summary, verbose=False)
        set_regimes(hard=True)
        hard = run_seeds(args.summary, verbose=False)
        set_regimes(hard=False)
        print("easy:", easy)
        print("hard:", hard)
        print("chart saved to", plot_summary(easy, hard))
        return

    set_regimes(args.hard)

    if args.seeds:
        run_seeds(args.seeds)
        return

    df, _, gate, always, gated, rec = simulate(args.seed)
    table = pd.DataFrame({"signal always on": stats(always), "signal + regime gate": stats(gated)})
    print(table.round(2).to_string())
    print()
    for k, v in rec.items():
        print(f"{k}: {v:.2f}")
    print("chart saved to", plot(df, gate, always, gated))


if __name__ == "__main__":
    main()
