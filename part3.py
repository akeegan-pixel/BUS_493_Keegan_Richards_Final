#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 18:29:05 2026

@author: grantrichards
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as sco
from fda_utils import monthly_returns

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

warnings.simplefilter("ignore", FutureWarning)
plt.rcParams["figure.figsize"] = (12, 6)

TICKERS = ["MSFT", "JPM", "COST", "JNJ", "CAT"]
SECTORS = {"MSFT": "Technology", "JPM": "Financials", "COST": "Retail",
           "JNJ": "Healthcare", "CAT": "Industrials"}
START = "2016-01-01"
END = "2026-11-01"
MONTHS = 12          
N_BOOT = 500          
SEED = 42              

os.makedirs("figures", exist_ok=True)

# 1. Expected returns and covariance matrix, annualized

monthly = monthly_returns(TICKERS, START, END).dropna()
print(f"Sample: {monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m}, {len(monthly)} months")

mu = monthly.mean().to_numpy() * MONTHS
cov = monthly.cov().to_numpy() * MONTHS
n = len(TICKERS)

print("\nAnnualized expected returns")
print(pd.Series(mu, index=TICKERS).round(4))
print("\nAnnualized volatility (sqrt of diagonal of cov)")
print(pd.Series(np.sqrt(np.diag(cov)), index=TICKERS).round(4))
print("\nAnnualized covariance matrix")
print(pd.DataFrame(cov, index=TICKERS, columns=TICKERS).round(4))
print("\nCorrelation matrix")
print(monthly.corr().round(2))

def port_vol(w, cov_m):
    return np.sqrt(w @ cov_m @ w)            # sqrt(w' Sigma w)

sum_to_one = {"type": "eq", "fun": lambda w: w.sum() - 1}   # fully invested
bounds = [(0, 1)] * n                                      # long-only
start_guess = np.full(n, 1 / n)                            # start at equal weights

def min_variance(cov_m):
    fit = sco.minimize(port_vol, start_guess, args=(cov_m,), method="SLSQP",
                       bounds=bounds, constraints=[sum_to_one])
    return fit.x

def max_sharpe(mu_v, cov_m):
    neg_sharpe = lambda w: -(w @ mu_v) / port_vol(w, cov_m)   # rf = 0
    fit = sco.minimize(neg_sharpe, start_guess, method="SLSQP",
                       bounds=bounds, constraints=[sum_to_one])
    return fit.x

def stats(w):
    r, v = w @ mu, port_vol(w, cov)
    return r, v, r / v


# 3. Max-Sharpe and global minimum-variance portfolios (full sample)

w_gmv = min_variance(cov)
w_ms = max_sharpe(mu, cov)
w_eq = start_guess.copy()

table = pd.DataFrame(index=TICKERS)
table["Max-Sharpe"] = w_ms
table["Min-variance"] = w_gmv
table["Equal weight"] = w_eq
print("\nWeights")
print(table.round(3))

perf = pd.DataFrame({name: stats(w) for name, w in
                     [("Max-Sharpe", w_ms), ("Min-variance", w_gmv), ("Equal weight", w_eq)]},
                    index=["Expected return", "Volatility", "Sharpe (rf=0)"]).T
print("\nPerformance (annualized, in-sample)")
print(perf.round(3))

sector_w = table.groupby(pd.Series(SECTORS)).sum()
print("\nWeights by sector")
print(sector_w.round(3))


# 2. Long-only efficient frontier (target-return grid)


targets = np.linspace(w_gmv @ mu, mu.max(), 50)
frontier_vols = []
for target in targets:
    hit = {"type": "eq", "fun": lambda w, t=target: w @ mu - t}
    fit = sco.minimize(port_vol, start_guess, args=(cov,), method="SLSQP",
                       bounds=bounds, constraints=[sum_to_one, hit])
    frontier_vols.append(fit.fun)

fig, ax = plt.subplots()
ax.plot(frontier_vols, targets, "b-", linewidth=3, label="Efficient frontier (long-only)")
vols = np.sqrt(np.diag(cov))
ax.scatter(vols, mu, color="black", s=60, label="Individual stocks")
for name, x, y in zip(TICKERS, vols, mu):
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 6))
ax.scatter(stats(w_ms)[1], stats(w_ms)[0], marker="*", s=300, color="green", label="Max Sharpe")
ax.scatter(stats(w_gmv)[1], stats(w_gmv)[0], marker="P", s=150, color="red", label="Min variance")
ax.scatter(stats(w_eq)[1], stats(w_eq)[0], marker="D", s=100, color="orange", label="Equal weight")
ax.set(xlabel="Volatility (annualized)", ylabel="Expected return (annualized)",
       title=f"Long-only efficient frontier, {monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m}")
ax.legend()
plt.savefig("figures/p3_efficient_frontier.png", dpi=200, bbox_inches="tight")
plt.show()


# 4a. Split-sample weight stability


half = len(monthly) // 2
first, second = monthly.iloc[:half], monthly.iloc[half:]
mu_1 = first.mean().to_numpy() * MONTHS
mu_2 = second.mean().to_numpy() * MONTHS

split = pd.DataFrame({
    "mu first half": mu_1, "mu second half": mu_2,
    "Max-Sharpe first half": max_sharpe(mu_1, cov),
    "Max-Sharpe second half": max_sharpe(mu_2, cov),
}, index=TICKERS)
print(f"\nSplit sample: first half {first.index[0]:%Y-%m} to {first.index[-1]:%Y-%m} ({len(first)} months), "
      f"second half {second.index[0]:%Y-%m} to {second.index[-1]:%Y-%m} ({len(second)} months)")
print(split.round(3))


# 4b. Bootstrap weight stability
rng = np.random.default_rng(SEED)
boot_w = np.zeros((N_BOOT, n))
for b in range(N_BOOT):
    sample = monthly.iloc[rng.integers(0, len(monthly), len(monthly))]
    boot_w[b] = max_sharpe(sample.mean().to_numpy() * MONTHS, sample.cov().to_numpy() * MONTHS)

boot = pd.DataFrame({"Mean weight": boot_w.mean(axis=0),
                     "SD of weight": boot_w.std(axis=0),
                     "5th pct": np.percentile(boot_w, 5, axis=0),
                     "95th pct": np.percentile(boot_w, 95, axis=0),
                     "Share of draws with weight > 1%": (boot_w > 0.01).mean(axis=0)},
                    index=TICKERS)
print(f"\nBootstrap ({N_BOOT} draws) of max-Sharpe weights")
print(boot.round(3))

largest = int(np.argmax(w_ms))
print(f"\nLargest full-sample max-Sharpe holding: {TICKERS[largest]} at {w_ms[largest]:.1%}")
print(f"Bootstrap SD of that weight: {boot_w[:, largest].std():.3f}")

# Stability figure: boxplot of bootstrap weights
fig, ax = plt.subplots()
ax.boxplot(boot_w)
ax.set_xticklabels(TICKERS)
ax.scatter(range(1, n + 1), w_ms, color="green", marker="*", s=200, zorder=3, label="Full-sample max-Sharpe")
ax.set(ylabel="Max-Sharpe weight", title=f"Bootstrap distribution of max-Sharpe weights ({N_BOOT} draws)")
ax.legend()
plt.savefig("figures/p3_bootstrap_weights.png", dpi=200, bbox_inches="tight")
plt.show()


# Save tables

tag = "addendum" if END > "2026-11-01" else "main"
table.to_csv(f"p3_weights_{tag}.csv")
perf.to_csv(f"p3_performance_{tag}.csv")
split.to_csv(f"p3_split_sample_{tag}.csv")
boot.to_csv(f"p3_bootstrap_{tag}.csv")
print(f"\nSaved tables with tag '{tag}'")