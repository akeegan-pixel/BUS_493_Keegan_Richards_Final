"""
Created on Tue Dec  1 08:27:51 2026

@author: Alain
"""
"""Part 1: volatility"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from arch import arch_model

from fda_utils import get_prices

pd.set_option("display.max_columns", None)     
pd.set_option("display.width", 250)
pd.set_option("display.expand_frame_repr", False)

START = "2016-01-01"
END = "2026-12-01"
TICKERS = ["MSFT", "JPM", "COST", "JNJ", "CAT"]
SECTORS = {"MSFT": "Technology", "JPM": "Financials", "COST": "Consumer staples",
           "JNJ": "Health care", "CAT": "Industrials"}
TRADING_DAYS = 252


# 0. Data and returns:

prices = pd.DataFrame({t: get_prices(t, START, END)[t] for t in TICKERS}).dropna()
log_prices = np.log(prices)
rets = 100 * log_prices.diff().dropna()

print(f"{len(prices)} trading days, {prices.index[0].date()} to {prices.index[-1].date()}")
print(prices.tail(3).round(2))

#1: Stationarity:
    
def adf_test(x):
    indices = ["Test Statistic", "p-value",
               "# of Lags Used", "# of Observations Used"]
    adf_test = adfuller(x, autolag="AIC")
    results = pd.Series(adf_test[0:4], index=indices)
    for key, value in adf_test[4].items():
        results[f"Critical Value ({key})"] = value
    return results


def kpss_test(x, h0_type="c"):
    indices = ["Test Statistic", "p-value", "# of Lags"]
    kpss_test = kpss(x, regression=h0_type)
    results = pd.Series(kpss_test[0:3], index=indices)
    for key, value in kpss_test[3].items():
        results[f"Critical Value ({key})"] = value
    return results

results = {}
for ticker in TICKERS:
    results[ticker] = {
        "ADF": adf_test(prices[ticker]),
        "KPSS": kpss_test(prices[ticker])
    }

# Print results
for ticker in TICKERS:
    print(f"\n{'='*40}")
    print(f"{ticker} ({SECTORS[ticker]})")
    print(f"{'='*40}")

    print("\nADF Test:")
    print(results[ticker]["ADF"])

    print("\nKPSS Test:")
    print(results[ticker]["KPSS"])


"""Transform to get rid of stationarity: Log returns"""
results_rets = {}
for ticker in TICKERS:
    results_rets[ticker] = {
        "ADF": adf_test(rets[ticker]),
        "KPSS": kpss_test(rets[ticker])
    }

# Print results for rets
for ticker in TICKERS:
    print(f"\n{'='*40}")
    print(f"{ticker} ({SECTORS[ticker]})")
    print(f"{'='*40}")

    print("\nADF Test:")
    print(results_rets[ticker]["ADF"])

    print("\nKPSS Test:")
    print(results_rets[ticker]["KPSS"])

"""now they are non-stationary

verdict and visual:"""


# Stationarity results for prices
stationarity_rows = []

for ticker in TICKERS:
    adf_p = results[ticker]["ADF"]["p-value"]
    kpss_p = results[ticker]["KPSS"]["p-value"]

    if adf_p < 0.05 and kpss_p >= 0.05:
        verdict = "Stationary"
    elif adf_p >= 0.05 and kpss_p < 0.05:
        verdict = "Non-stationary"
    elif adf_p < 0.05 and kpss_p < 0.05:
        verdict = "Conflicting results"
    else:
        verdict = "Inconclusive"

    stationarity_rows.append({
        "Ticker": ticker,
        "ADF p": adf_p,
        "KPSS p": kpss_p,
        "verdict": verdict
    })

stationarity = pd.DataFrame(stationarity_rows).set_index("Ticker")


# Stationarity results for returns
stationarity_rets_rows = []

for ticker in TICKERS:
    adf_p = results_rets[ticker]["ADF"]["p-value"]
    kpss_p = results_rets[ticker]["KPSS"]["p-value"]

    if adf_p < 0.05 and kpss_p >= 0.05:
        verdict = "Stationary"
    elif adf_p >= 0.05 and kpss_p < 0.05:
        verdict = "Non-stationary"
    elif adf_p < 0.05 and kpss_p < 0.05:
        verdict = "Conflicting results"
    else:
        verdict = "Inconclusive"

    stationarity_rets_rows.append({
        "Ticker": ticker,
        "ADF p": adf_p,
        "KPSS p": kpss_p,
        "verdict": verdict
    })

stationarity_rets = pd.DataFrame(stationarity_rets_rows).set_index("Ticker")


# Plot prices and returns together
for t in TICKERS:
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # Price levels
    row = stationarity.loc[t]
    prices[t].plot(ax=axes[0], linewidth=0.8)

    axes[0].set_title(
        f"{t} ({SECTORS[t]}) - Prices: "
        f"ADF p = {row['ADF p']:.3f}, "
        f"KPSS p = {row['KPSS p']:.3f} -> {row['verdict']}",
        fontsize=10
    )
    axes[0].set_ylabel("Price")
    axes[0].set_xlabel("")

    # Returns
    row_rets = stationarity_rets.loc[t]
    rets[t].plot(ax=axes[1], linewidth=0.8)

    axes[1].set_title(
        f"{t} ({SECTORS[t]}) - Returns: "
        f"ADF p = {row_rets['ADF p']:.3f}, "
        f"KPSS p = {row_rets['KPSS p']:.3f} -> {row_rets['verdict']}",
        fontsize=10
    )
    axes[1].set_ylabel("Returns")
    axes[1].set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(f"p1_stationarity_{t}.png", dpi=150)
    plt.show()
    
    
    
#2: Autocorrelation vs heteroskedasticity

#ACF test:

NLAGS = 10
lags = pd.Index(range(1, NLAGS + 1), name="lag")

acf_tables = {}
for t in TICKERS:
    r = rets[t]
    acf_tables[t] = pd.DataFrame({"returns": acf(r, nlags=NLAGS)[1:],
                                  "squared returns": acf(r ** 2, nlags=NLAGS)[1:]},
                                 index=lags)

print("\n=== 2. First 10 autocorrelations: returns | squared returns ===")
print(pd.concat(acf_tables, axis=1).round(3))

#ljungbox bands: 
lb_rows = []
for t in TICKERS:
    r = rets[t]
    band = 1.96 / np.sqrt(len(r))                
    lb_ret = acorr_ljungbox(r, lags=[NLAGS])
    lb_sq = acorr_ljungbox(r ** 2, lags=[NLAGS])
    lb_rows.append({"stock": t,
                    "95% band": band,
                    "lags outside band (returns)": int((acf_tables[t]["returns"].abs() > band).sum()),
                    "lags outside band (squared)": int((acf_tables[t]["squared returns"].abs() > band).sum()),
                    "Ljung-Box(10) p, returns": lb_ret["lb_pvalue"].iloc[0],
                    "Ljung-Box(10) p, squared": lb_sq["lb_pvalue"].iloc[0]})
lb = pd.DataFrame(lb_rows).set_index("stock")
print("\nSignificance summary (returns should be near zero, squared returns should not):")
print(lb.round(4))

#visual:
fig, axes = plt.subplots(len(TICKERS), 2, figsize=(11, 12), sharex=True, sharey="col")
for i, t in enumerate(TICKERS):
    band = lb.loc[t, "95% band"]
    for j, col in enumerate(["returns", "squared returns"]):
        ax = axes[i, j]
        ax.bar(acf_tables[t].index, acf_tables[t][col], color="steelblue")
        ax.axhline(band, color="red", linestyle="--", linewidth=1)
        ax.axhline(-band, color="red", linestyle="--", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"{t}: ACF of {col}", fontsize=10)
axes[-1, 0].set_xlabel("lag")
axes[-1, 1].set_xlabel("lag")
fig.tight_layout()
fig.savefig("p1_acf_returns_vs_squared.png", dpi=150)
plt.show()
    
#3: GARCH: 
fits = {}
param_rows = []
summary_rows = []

for t in TICKERS:
    r = rets[t]
    res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    fits[t] = res

    for name in ["mu", "omega", "alpha[1]", "beta[1]"]:
        param_rows.append({"stock": t, "parameter": name,
                           "coef": res.params[name],
                           "std err": res.std_err[name],
                           "p-value": res.pvalues[name]})

    omega, alpha, beta = res.params["omega"], res.params["alpha[1]"], res.params["beta[1]"]
    persistence = alpha + beta
    if persistence < 1:
        half_life = np.log(0.5) / np.log(persistence)
        long_run_var = omega / (1 - persistence)            
        long_run_vol_ann = np.sqrt(long_run_var * TRADING_DAYS)  
    else:
        half_life = long_run_var = long_run_vol_ann = np.nan

    sample_vol_ann = r.std() * np.sqrt(TRADING_DAYS)        

    summary_rows.append({"stock": t,
                         "sector": SECTORS[t],
                         "alpha": alpha,
                         "beta": beta,
                         "persistence": persistence,
                         "half-life (days)": half_life,
                         "long-run vol (ann.)": long_run_vol_ann,
                         "sample vol (ann.)": sample_vol_ann,
                         "gap (pts)": long_run_vol_ann - sample_vol_ann,
                         "current vol (ann.)": res.conditional_volatility.iloc[-1] * np.sqrt(TRADING_DAYS),
                         "boundary?": "YES: use sample vol" if persistence >= 0.9999 else ""})

param_table = pd.DataFrame(param_rows).set_index(["stock", "parameter"])
summary = pd.DataFrame(summary_rows).set_index("stock")

print("\n=== 3. GARCH(1,1), constant mean: parameters ===")
print(param_table.round(4))
print("\nPersistence, half-life, long-run vs sample volatility:")
print(summary.round(3))


#visual
fig, axes = plt.subplots(len(TICKERS), 1, figsize=(11, 12), sharex=True)
for ax, t in zip(axes, TICKERS):
    (fits[t].conditional_volatility * np.sqrt(TRADING_DAYS)).plot(
        ax=ax, linewidth=0.8, label="GARCH conditional vol")
    ax.axhline(summary.loc[t, "sample vol (ann.)"], color="black", linestyle="--",
               linewidth=1, label="sample vol")
    if np.isfinite(summary.loc[t, "long-run vol (ann.)"]):
        ax.axhline(summary.loc[t, "long-run vol (ann.)"], color="red", linestyle=":",
                   linewidth=1.3, label="GARCH long-run vol")
    ax.set_title(f"{t} ({SECTORS[t]}): annualised conditional volatility", fontsize=10)
    ax.set_ylabel("% per year")
    ax.set_xlabel("")
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("p1_garch_conditional_vol.png", dpi=150)
plt.show()
