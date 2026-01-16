from flask import Flask, render_template, jsonify
import pandas as pd
import yfinance as yf
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from datetime import datetime
import io
import sys

app = Flask(__name__)

training_timestamp = None
training_log = []

def get_stock_predictions():
    global training_timestamp, training_log
    try:
        training_log = []
        training_start = datetime.now()
        training_log.append(f"[{training_start.strftime('%H:%M:%S')}] Starting LightGBM model training...")
        
        ticker = "AAPL"
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Downloading {ticker} stock data...")
        data = yf.download(ticker, start="2004-01-01", end="2026-01-16", interval="1d")
        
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
        
        data.dropna(inplace=True)
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Prepared {len(data)} data points with technical indicators")
        
        split = int(len(data) * 0.8)
        train = data.iloc[:split]
        test = data.iloc[split:]
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Train/test split: {len(train)} train, {len(test)} test samples")
        
        FEATURES = ['Open', 'High', 'Low', 'Close', 'Volume', 'return_1', 'return_3', 
                    'return_5', 'volatility_5', 'volatility_10', 'ma_5', 'ma_10', 'ma_20']
        
        X_train = train[FEATURES]
        X_test = test[FEATURES]
        
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Training T+1 prediction model (400 trees, lr=0.03, depth=6)...")
        model_t1 = LGBMRegressor(n_estimators=400, learning_rate=0.03, max_depth=6, 
                                 subsample=1.0, colsample_bytree=1.0, random_state=7,
                                 deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
        model_t1.fit(X_train, train["target_t1"])
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] T+1 model training complete")
        
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Training T+2 prediction model...")
        model_t2 = LGBMRegressor(n_estimators=400, learning_rate=0.03, max_depth=6,
                                 subsample=1.0, colsample_bytree=1.0, random_state=7,
                                 deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
        model_t2.fit(X_train, train["target_t2"])
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] T+2 model training complete")
        
        pred_t1 = model_t1.predict(X_test)
        pred_t2 = model_t2.predict(X_test)
        
        mae_t1 = mean_absolute_error(test["target_t1"], pred_t1)
        mae_t2 = mean_absolute_error(test["target_t2"], pred_t2)
        rmse_t1 = np.sqrt(mean_squared_error(test["target_t1"], pred_t1))
        rmse_t2 = np.sqrt(mean_squared_error(test["target_t2"], pred_t2))
        r2_t1 = r2_score(test["target_t1"], pred_t1)
        r2_t2 = r2_score(test["target_t2"], pred_t2)
        training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Model evaluation complete - MAE(T+1): {mae_t1:.4f}, R²(T+1): {r2_t1:.4f}")
        
        latest = data[FEATURES].iloc[-1:]
        last_close = data["Close"].iloc[-1]
        
        ret_1 = model_t1.predict(latest)[0]
        ret_2 = model_t2.predict(latest)[0]
        
        price_t1 = last_close * (1 + ret_1)
        price_t2 = last_close * (1 + ret_2)
        
        training_end = datetime.now()
        training_duration = (training_end - training_start).total_seconds()
        training_timestamp = training_end
        training_log.append(f"[{training_end.strftime('%H:%M:%S')}] Training complete in {training_duration:.2f} seconds")
        training_log.append(f"[{training_end.strftime('%H:%M:%S')}] Predictions: T+1=${price_t1:.2f} ({((price_t1-last_close)/last_close*100):+.2f}%), T+2=${price_t2:.2f}")
        
        return {
            'current_price': round(float(last_close), 2),
            'tomorrow': {
                'price': round(float(price_t1), 2),
                'change': round(float((price_t1 - last_close) / last_close * 100), 2)
            },
            'day_2': {
                'price': round(float(price_t2), 2),
                'change': round(float((price_t2 - price_t1) / price_t1 * 100), 2)
            },
            'metrics': {
                'mae_t1': round(float(mae_t1), 4),
                'mae_t2': round(float(mae_t2), 4),
                'rmse_t1': round(float(rmse_t1), 4),
                'rmse_t2': round(float(rmse_t2), 4),
                'r2_t1': round(float(r2_t1), 4),
                'r2_t2': round(float(r2_t2), 4)
            }
        }
    except Exception as e:
        return {'error': str(e)}

def get_sentiment_analysis():
    try:
        df = pd.read_csv('apple_news.csv')
        
        sentiment_counts = df['sentiment'].value_counts().to_dict()
        total = len(df)
        
        recent_articles = df.head(10)[['title', 'sentiment', 'date_only', 'source']].to_dict('records')
        
        return {
            'total_articles': total,
            'positive': sentiment_counts.get('Positive', 0),
            'negative': sentiment_counts.get('Negative', 0),
            'neutral': sentiment_counts.get('Neutral', 0),
            'positive_pct': round((sentiment_counts.get('Positive', 0) / total) * 100, 1),
            'negative_pct': round((sentiment_counts.get('Negative', 0) / total) * 100, 1),
            'neutral_pct': round((sentiment_counts.get('Neutral', 0) / total) * 100, 1),
            'recent_articles': recent_articles
        }
    except Exception as e:
        return {'error': str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    predictions = get_stock_predictions()
    sentiment = get_sentiment_analysis()
    
    return jsonify({
        'predictions': predictions,
        'sentiment': sentiment,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'training_timestamp': training_timestamp.strftime('%Y-%m-%d %H:%M:%S') if training_timestamp else None,
        'training_log': training_log
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
