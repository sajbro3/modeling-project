
#SOFE 4820U - Stock Price Trend Modeling
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

#Load Data
TICKER = "IXIC"
df = pd.read_csv(r"C:/Users/vsaji/OneDrive/Desktop/year 4/modeling/indexData.csv")
df = df[df["Index"] == TICKER].copy()
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").dropna(subset=["Close"]).reset_index(drop=True)
print(f"Loaded {len(df)} rows for {TICKER}")

#Feature Engineering
# Create lag features (previous prices) to help predict future price
for lag in [1, 2, 3, 5, 10]:
    df[f"lag_{lag}"] = df["Close"].shift(lag)
df["rolling_mean_5"]  = df["Close"].rolling(5).mean()
df["rolling_mean_20"] = df["Close"].rolling(20).mean()
df = df.dropna().reset_index(drop=True)

#Train/Test Split (80% train, 20% test) 
feat_cols = [c for c in df.columns if c not in ["Date","Close","Index","Open","High","Low","Adj Close","Volume"]]
X = df[feat_cols].values
y = df["Close"].values
dates = df["Date"].values
split = int(len(df) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
dates_test = dates[split:]

#Model 1: Linear Regression 
print("\n--- Linear Regression ---")
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred_lr))
mae  = mean_absolute_error(y_test, pred_lr)
mape = np.mean(np.abs((y_test - pred_lr) / y_test)) * 100
print(f"RMSE: {rmse:.2f}  MAE: {mae:.2f}  MAPE: {mape:.2f}%")

# ── Model 2: Random Forest ────────────────────────────────────────────────────
print("\n--- Random Forest ---")
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred_rf))
mae  = mean_absolute_error(y_test, pred_rf)
mape = np.mean(np.abs((y_test - pred_rf) / y_test)) * 100
print(f"RMSE: {rmse:.2f}  MAE: {mae:.2f}  MAPE: {mape:.2f}%")

# ── Model 3: Monte Carlo Simulation (GBM) ────────────────────────────────────
print("\n--- Monte Carlo Simulation ---")
log_returns = np.log(df["Close"] / df["Close"].shift(1)).dropna()
mu    = log_returns.mean()   # average daily return
sigma = log_returns.std()    # daily volatility
S0    = df["Close"].iloc[-1] # starting price (most recent)

n_simulations = 500
n_days = 252  # 1 trading year
sims = np.zeros((n_days, n_simulations))

for i in range(n_simulations):
    prices = [S0]
    for _ in range(n_days - 1):
        # Each day: price = previous price * random shock
        shock = np.random.normal(mu, sigma)
        prices.append(prices[-1] * np.exp(shock))
    sims[:, i] = prices

p5  = np.percentile(sims, 5,  axis=1)  # worst case
p50 = np.percentile(sims, 50, axis=1)  # median
p95 = np.percentile(sims, 95, axis=1)  # best case

print(f"Starting Price:  {S0:.2f}")
print(f"Median Forecast: {p50[-1]:.2f}")
print(f"Bear Case (5th): {p5[-1]:.2f}")
print(f"Bull Case (95th):{p95[-1]:.2f}")

#Plots 
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f"{TICKER} – Stock Price Simulation", fontsize=14, fontweight="bold")
dt = pd.to_datetime(dates_test)

# Plot 1: Linear Regression
axes[0].plot(dt, y_test,  label="Actual",           color="gray")
axes[0].plot(dt, pred_lr, label="Linear Regression", color="steelblue")
axes[0].set_title("Linear Regression")
axes[0].legend(); axes[0].grid(alpha=0.3)

# Plot 2: Random Forest
axes[1].plot(dt, y_test,  label="Actual",        color="gray")
axes[1].plot(dt, pred_rf, label="Random Forest", color="seagreen")
axes[1].set_title("Random Forest")
axes[1].legend(); axes[1].grid(alpha=0.3)

# Plot 3: Monte Carlo
days = np.arange(n_days)
axes[2].fill_between(days, p5, p95, alpha=0.2, color="steelblue", label="5–95th pct.")
axes[2].plot(days, p50, color="tomato", linewidth=2, label="Median")
axes[2].axhline(S0, linestyle="--", color="gray", label=f"Start {S0:.0f}")
axes[2].set_title("Monte Carlo (500 paths, 252 days)")
axes[2].set_xlabel("Trading Days")
axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
#saves all 3 plots
plt.savefig(r"C:/Users/vsaji/OneDrive/Desktop/year 4/modeling/stock_results.png", dpi=150)
plt.show()
