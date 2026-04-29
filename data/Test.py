# ============================================================
# PHASE 1: DATA COLLECTION, CLEANING & VOLATILITY CLASSIFICATION
# ============================================================

# =========================
# 1. IMPORT LIBRARIES
# =========================
# yfinance: download financial data
# pandas: data manipulation
# numpy: numerical operations

import yfinance as yf
import pandas as pd
import numpy as np

# =========================
# 2. DEFINE STOCK UNIVERSE
# =========================
# A diversified pool of Bursa Malaysia stocks is used to:
# - avoid selection bias
# - allow volatility classification to emerge from data
# - ensure fair comparison across sectors and market caps

stocks = [
    "1155.KL","1295.KL","1023.KL","5347.KL","5225.KL",
    "5819.KL","1961.KL","2445.KL","3816.KL","6012.KL",
    "4863.KL","6888.KL","1082.KL","5183.KL","6033.KL",
    "1818.KL","4707.KL","4197.KL","3182.KL","4715.KL",
    "1066.KL","2488.KL","4677.KL","6742.KL","5211.KL",
    "5296.KL","7113.KL","7106.KL","6947.KL","5285.KL",
    "0138.KL","7277.KL","7084.KL","7203.KL","1619.KL"
    
]

# =========================
# 3. DOWNLOAD DATA (3-YEAR WINDOW)
# =========================
# A rolling 3-year period is used to:
# - capture recent market conditions
# - avoid outdated structural effects (e.g. COVID spike)
# - ensure sufficient observations for time series modelling (~750 trading days)

price_data = pd.DataFrame()

loaded = []
failed = []

for ticker in stocks:
    try:
        df = yf.download(ticker, period="3y", progress=False)

        # Validate dataset
        if df.empty or "Close" not in df.columns:
            failed.append(ticker)
            continue

        # Use closing price:
        # Adjusted prices are not consistently available for Bursa stocks
        # Close price is sufficient for return-based modelling
        price_data[ticker] = df["Close"]
        loaded.append(ticker)

    except:
        failed.append(ticker)

# Summary instead of verbose printing (clean output)
print(f"\nStocks loaded successfully: {len(loaded)}")
print(f"Stocks failed: {len(failed)}")

# Ensure data exists
if price_data.empty:
    raise ValueError("No valid data downloaded. Check tickers or connection.")

# =========================
# 4. DATA CLEANING
# =========================
# Forward-fill missing values:
# - financial time series may have missing days (holidays, illiquidity)
# - forward fill assumes last available price holds

price_data = price_data.ffill()

# Remove stocks with excessive missing data:
# - retain stocks with at least 90% valid observations
# - avoids distortion from illiquid or incomplete series

threshold = int(0.9 * len(price_data))
price_data = price_data.dropna(axis=1, thresh=threshold)

# Drop remaining missing rows
price_data = price_data.dropna()

print(f"\nStocks after cleaning: {price_data.shape[1]}")

# =========================
# 5. COMPUTE LOG RETURNS
# =========================
# Log returns are used instead of price differences because:
# - they normalise scale differences across stocks
# - they are additive over time
# - required for statistical modelling (stationarity properties)

returns = np.log(price_data / price_data.shift(1)).dropna()

# =========================
# 6. COMPUTE VOLATILITY
# =========================
# Volatility is measured as standard deviation of daily returns
# This represents dispersion (risk) of price movements

volatility = returns.std().sort_values(ascending=False)

# Annualise volatility:
# - assumes 252 trading days per year
# - allows financial interpretation of risk

annual_volatility = volatility * np.sqrt(252)

# =========================
# 7. CREATE VOLATILITY TABLE
# =========================
vol_table = pd.DataFrame({
    "Daily Volatility": volatility,
    "Annualised Volatility": annual_volatility
})

print("\n=== Volatility Ranking ===")
print(vol_table)

# =========================
# 8. SELECT HIGH & LOW VOLATILITY STOCKS
# =========================
# Selection is based purely on statistical dispersion (objective measure)

high_vol_stock = volatility.idxmax()
low_vol_stock = volatility.idxmin()

# Check strength of contrast
vol_ratio = volatility[high_vol_stock] / volatility[low_vol_stock]

print("\nSelected Stocks:")
print(f"High Volatility: {high_vol_stock}")
print(f"Low Volatility: {low_vol_stock}")
print(f"Volatility Ratio: {vol_ratio:.2f}x")

if vol_ratio < 2:
    print("⚠️ Weak volatility contrast — may affect analysis strength")

# =========================
# 9. FINAL SELECTION (FOR ARIMA PHASE)
# =========================
# Based on results, we proceed with:
# - High volatility: Top Glove (7113.KL)
# - Low volatility: Maybank (1155.KL)

# Justification:
# - Top Glove exhibits the highest return dispersion
# - Maybank exhibits the lowest volatility and stable price behaviour
# - Strong contrast improves validity of forecasting comparison

selected_prices = price_data[[high_vol_stock, low_vol_stock]]
returns_selected = returns[[high_vol_stock, low_vol_stock]]

# =========================
# 10. DATA SUFFICIENCY CHECK
# =========================

trading_days = len(selected_prices)
years = trading_days / 252

print("\n=== Data Sufficiency Check ===")
print(f"Date range: {selected_prices.index.min()} to {selected_prices.index.max()}")
print(f"Trading days: {trading_days}")
print(f"Equivalent years: {years:.2f}")

assert years >= 2.0, "Dataset does not meet minimum 2-year requirement"

# =========================
# 11. SUMMARY STATISTICS
# =========================

summary_stats = pd.DataFrame({
    "Type": ["High Risk", "Low Risk"],
    "Stock": [high_vol_stock, low_vol_stock],
    "Daily Volatility": [volatility[high_vol_stock], volatility[low_vol_stock]],
    "Annualised Volatility": [annual_volatility[high_vol_stock], annual_volatility[low_vol_stock]],
    "Mean Price (RM)": [
        selected_prices[high_vol_stock].mean(),
        selected_prices[low_vol_stock].mean()
    ]
})

print("\n=== Selected Pair Summary ===")
print(summary_stats)

# =========================
# 12. EXPORT DATASETS (REPRODUCIBILITY)
# =========================
# Purpose:
# - Ensures full reproducibility of results
# - Allows lecturer to verify:
#   (1) raw price series
#   (2) transformed returns
#   (3) selected high vs low volatility stocks

# This aligns with academic best practice: transparent and auditable workflow
import os

# Create folder if not exists
os.makedirs("output", exist_ok=True)

# Save selected price data (used for ARIMA)
selected_prices.to_csv("output/selected_prices.csv")

# Save selected returns (used for volatility & modelling)
returns_selected.to_csv("output/selected_returns.csv")

# Save full volatility ranking (evidence of selection logic)
vol_table.to_csv("output/volatility_ranking.csv")

# Save summary statistics table
summary_stats.to_csv("output/selected_summary_stats.csv", index=False)

print("\n✅ Selected datasets exported successfully")


# =========================
# PHASE 2 — STEP 1: VISUALISATION
# =========================

import matplotlib.pyplot as plt

# Plot price series for both stocks
plt.figure(figsize=(12,6))

for col in selected_prices.columns:
    plt.plot(selected_prices[col], label=col)

plt.title("Price Series (3-Year Window)")
plt.xlabel("Date")
plt.ylabel("Price (RM)")
plt.legend()
plt.show()

# =========================
# STEP 2: ADF TEST (STATIONARITY)
# =========================

from statsmodels.tsa.stattools import adfuller

def adf_test(series, name):
    result = adfuller(series)
    
    print(f"\nADF Test for {name}")
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.4f}")
    
    if result[1] < 0.05:
        print("Result: Stationary (Reject H0)")
    else:
        print("Result: Non-Stationary (Fail to Reject H0)")

# Run test on price series
for col in selected_prices.columns:
    adf_test(selected_prices[col], col)

# =========================
# STEP 3: DIFFERENCING
# =========================

# First difference
diff_prices = selected_prices.diff().dropna()

# Plot differenced series
plt.figure(figsize=(12,6))

for col in diff_prices.columns:
    plt.plot(diff_prices[col], label=col)

plt.title("Differenced Price Series")
plt.legend()
plt.show()

# Test again after differencing
for col in diff_prices.columns:
    adf_test(diff_prices[col], col + " (Differenced)")

# =========================
# STEP 4: ACF & PACF
# =========================

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

for col in diff_prices.columns:
    fig, ax = plt.subplots(1,2, figsize=(12,4))
    
    plot_acf(diff_prices[col], ax=ax[0])
    plot_pacf(diff_prices[col], ax=ax[1])
    
    fig.suptitle(f"ACF & PACF for {col}")
    plt.show()

