import yfinance as yf
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from trends import safe_fetch_trends, keywords

ticker = "NVDA"
data = yf.download(
    ticker,
    start="2004-01-01",
    end="2024-01-01",
    interval="1d"
)

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data[['Open', 'High', 'Low', 'Close', 'Volume']]

data.columns = data.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)

data["return_1"] = data["Close"].pct_change()
data["return_3"] = data["Close"].pct_change(3)
data["return_5"] = data["Close"].pct_change(5)

data["volatility_5"] = data["return_1"].rolling(5).std()
data["volatility_10"] = data["return_1"].rolling(10).std()

data["ma_5"] = data["Close"].rolling(5).mean()
data["ma_10"] = data["Close"].rolling(10).mean()
data["ma_20"] = data["Close"].rolling(20).mean()

data["target_t1"] = data["Close"].shift(-1) / data["Close"] - 1
data["target_t2"] = data["Close"].shift(-2) / data["Close"] - 1
data["target_t3"] = data["Close"].shift(-3) / data["Close"] - 1

data.dropna(inplace=True)

# Load Google Trends data (optional enhancement)
try:
    trends_data = safe_fetch_trends(
        keywords,
        start="2004-01-01",
        end="2024-01-01"
    )
    print(f"✓ Loaded Google Trends data: {trends_data.shape}")
except Exception as e:
    print(f"⚠ Could not fetch trends data: {e}")
    trends_data = None

split = int(len(data) * 0.8)
train = data.iloc[:split]
test = data.iloc[split:]

FEATURES = [
    'Open','High','Low','Close','Volume',
    'return_1','return_3','return_5',
    'volatility_5','volatility_10',
    'ma_5','ma_10','ma_20'
]

X_train = train[FEATURES]
X_test = test[FEATURES]

def train_model(y):
    model = LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=6,
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=7,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1
    )
    model.fit(X_train, y)
    return model

model_t1 = train_model(train["target_t1"])
model_t2 = train_model(train["target_t2"])
model_t3 = train_model(train["target_t3"])

pred_t1 = model_t1.predict(X_test)
pred_t2 = model_t2.predict(X_test)
pred_t3 = model_t3.predict(X_test)

print("MAE T+1:", mean_absolute_error(test["target_t1"], pred_t1))
print("MAE T+2:", mean_absolute_error(test["target_t2"], pred_t2))
print("MAE T+3:", mean_absolute_error(test["target_t3"], pred_t3))

latest = data[FEATURES].iloc[-1:]

ret_1 = model_t1.predict(latest)[0]
ret_2 = model_t2.predict(latest)[0]
ret_3 = model_t3.predict(latest)[0]

last_close = data["Close"].iloc[-1]

price_t1 = last_close * (1 + ret_1)
price_t2 = last_close * (1 + ret_2)
price_t3 = last_close * (1 + ret_3)

def print_forecast(label, prev_price, curr_price):
    change = curr_price - prev_price
    pct = (change / prev_price) * 100
    sign = "+" if pct >= 0 else ""
    print(f"{label}: {curr_price:.2f} USD ({sign}{pct:.2f}%)")

print("Current price:", round(last_close, 2))
print_forecast("Tomorrow", last_close, price_t1)
print_forecast("Day 2", price_t1, price_t2)
print_forecast("Day 3", price_t2, price_t3)