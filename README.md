# Regime gate demo: deciding when not to trade

A small, self-contained Python example of an idea I work on in my PhD: put a separate
layer in front of a trading signal that recognises the current market state and only
lets the signal trade in the state that suits it.

It runs on **synthetic data**, so the true regime of every bar is known and you can see
how well the gate recognises it. It is a teaching example, not a trading system, and
not the code behind any of my research results.

![Same signal with and without the gate](images/regime_gate_demo.png)

## The idea in four steps

A trend-following signal makes money when the market trends and gives it back when the
market chops sideways. On its own it can't tell the difference, so it keeps firing.

1. **Describe recent behaviour** with two features: *efficiency* (how far price travelled
   compared with how much it moved about) and *volatility*.
2. **Group past bars into states** with K-Means.
3. **Name the tradeable state with a fixed rule after every refit**: the cluster whose
   centroid has the highest efficiency. K-Means labels are arbitrary and change from one
   fit to the next, so the rule has to be applied every time.
4. **Gate the signal**: trade only while the last completed bar sits in that state.

## Things that matter more than the clustering

- **Walk-forward.** Each fit only sees bars that had already closed.
- **Classify the last completed bar**, never the one still forming.
- **Fail closed.** No trading until the first model has been trained.
- **One configuration.** No tuning per series.
- **Test against a placebo.** Any gate that trades less will usually draw down less. The
  script compares the gate with random gates that are open for the same share of time.
  If it can't beat those, it isn't choosing well, it's just trading less.

## What it shows

Results over 50 synthetic price series per case (`--seeds 50`):

| | Regimes easy to tell apart | Regimes hard to tell apart (`--hard`) |
|---|---|---|
| Drawdown smaller than always-on | 50 / 50 | 48 / 50 |
| Sharpe higher than always-on | 49 / 50 | 14 / 50 |
| Beats a random gate with the same time in market | **50 / 50** | **22 / 50** |
| Share of open bars that were truly trending (median) | 80% | 60% |
| Share of choppy bars blocked (median) | 91% | 80% |

![Easy vs hard regimes](images/regime_gate_seeds.png)

When the regimes are distinct, the gate finds them and beats the placebo every time.
When they look alike, drawdown still falls in almost every case, but the gate does no
better than random timing. That is the case that looks most like real markets, and the
reason I don't treat a lower drawdown on its own as evidence.

## Run it

```bash
pip install -r requirements.txt
python regime_gate_demo.py                    # one series, prints stats and saves the chart
python regime_gate_demo.py --seeds 50         # robustness over 50 series
python regime_gate_demo.py --seeds 50 --hard  # regimes much harder to tell apart
python regime_gate_demo.py --summary 50       # both cases, saves the summary chart
```

All settings are at the top of `regime_gate_demo.py`. Try changing them.

## Licence

MIT. Use it, change it, learn from it.

**Nasser Minaei**, PhD researcher, machine learning for algorithmic trading ·
[LinkedIn](https://www.linkedin.com/in/naser-minaei-708b0926a/)
