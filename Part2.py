#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 18:02:01 2026
"""


import sys
import warnings
import pandas as pd
import statsmodels.formula.api as smf
import fda_data
from fda_utils import monthly_returns

warnings.simplefilter("ignore", FutureWarning)

## - CAPM 
TICKERS = ["MSFT", "JPM", "COST", "JNJ", "CAT"]
START = "2016-01-01"
END =  "2026-11-01"


ff3 = fda_data.famafrench("F-F_Research_Data_Factors", start=START, end=END)[0] / 100
ff3 = ff3.rename(columns={"Mkt-RF": "MKT"})


returns = monthly_returns(TICKERS, START, END)
returns.index = returns.index.to_period("M")
data = ff3.join(returns, how="inner")
print(f"Sample: {data.index[0]} to {data.index[-1]}, {len(data)} months")


rf_ann = data["RF"].mean() * 12
mrp_ann = data["MKT"].mean() * 12
print(f"r_f (annualised): {rf_ann:.2%} | Market risk premium (annualised): {mrp_ann:.2%}")


rows = []
for t in TICKERS:
    data["excess"] = data[t] - data["RF"]
    fit = smf.ols("excess ~ MKT", data=data).fit()
    beta = fit.params["MKT"]
    rows.append({
        "Ticker": t,
        "beta": beta,
        "SE(beta)": fit.bse["MKT"],
        "t(beta)": fit.tvalues["MKT"],
        "alpha (monthly)": fit.params["Intercept"],
        "SE(alpha)": fit.bse["Intercept"],
        "t(alpha)": fit.tvalues["Intercept"],
        "R2": fit.rsquared,
        "Required return (ann.)": rf_ann + beta * mrp_ann,   
        "Risk premium (ann.)": beta * mrp_ann,               
    })

capm = pd.DataFrame(rows).set_index("Ticker")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print(capm.round(4))

capm.to_csv(f"capm_results_{END}.csv")

## - FF3
rows = []
for t in TICKERS:
    data["excess"] = data[t] - data["RF"]
    fit = smf.ols("excess ~ MKT + SMB + HML", data=data).fit()
    row = {"Ticker": t}
    for name, label in [("Intercept", "alpha"), ("MKT", "b_MKT"),
                        ("SMB", "s_SMB"), ("HML", "h_HML")]:
        row[label] = fit.params[name]
        row[f"SE({label})"] = fit.bse[name]
        row[f"t({label})"] = fit.tvalues[name]
        row[f"p({label})"] = fit.pvalues[name]
    row["R2"] = fit.rsquared
    row["Adj R2"] = fit.rsquared_adj
    rows.append(row)

ff3_table = pd.DataFrame(rows).set_index("Ticker")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(ff3_table.round(4))

# Which loadings are significant at 5%?
sig = pd.DataFrame({label: ff3_table[f"p({label})"] < 0.05
                    for label in ["alpha", "b_MKT", "s_SMB", "h_HML"]})
print(sig)

ff3_table.to_csv(f"ff3_results_{END}.csv")

## Required-return table: CAPM vs FF3 (annualised)

smb_ann = data["SMB"].mean() * 12
hml_ann = data["HML"].mean() * 12
print(f"SMB premium (ann.): {smb_ann:.2%} | HML premium (ann.): {hml_ann:.2%}")

req = pd.DataFrame(index=TICKERS)
req["CAPM required"] = capm["Required return (ann.)"]
req["FF3 required"] = (rf_ann
                       + ff3_table["b_MKT"] * mrp_ann
                       + ff3_table["s_SMB"] * smb_ann
                       + ff3_table["h_HML"] * hml_ann)
req["Gap (FF3 - CAPM)"] = req["FF3 required"] - req["CAPM required"]

# Pieces of the FF3 number, so you can say which factor drives the gap
req["Market part"] = ff3_table["b_MKT"] * mrp_ann
req["SMB part"] = ff3_table["s_SMB"] * smb_ann
req["HML part"] = ff3_table["h_HML"] * hml_ann

print(req.round(4))
req.to_csv(f"required_returns_{END}.csv")