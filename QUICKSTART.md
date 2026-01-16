#  Quick Start Guide

Get up and running with the NVDA stock price predictor in minutes!

## Prerequisites

- Python 3.8 or higher
- pip package manager

## ⚡ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Adil-Aquil-Ahmad/MLCODEFEST.git
cd ML_Codefest
```

### 2. Install Dependencies

```bash
pip install yfinance pandas lightgbm scikit-learn pytrends requests openai
```

Or create a `requirements.txt`:

```txt
yfinance>=0.2.0
pandas>=1.5.0
lightgbm>=4.0.0
scikit-learn>=1.3.0
pytrends>=4.9.0
requests>=2.31.0
openai>=1.0.0
```

Then install:

```bash
pip install -r requirements.txt
```
### 3. Set OpenAI API Key (Optional for LLM Sentiment)

```bash
export OPENAI_API_KEY='your-openai-api-key-here'
```

Or add to your `~/.zshrc` or `~/.bashrc` for persistence.

**Note**: News sentiment analysis works without OpenAI - it falls back to rule-based analysis.
##  Running the Project

### Basic Usage

Run the main prediction pipeline:

```bash
python3 main.py
```

This will:
1. Download NVDA stock data from 2004-2024
2. Engineer technical features
3. Train 3 LightGBM models (T+1, T+2, T+3)
4. Fetch Google Trends data
5. Output predictions and performance metrics

### Expected Output

```
MAE T+1: 0.0234
MAE T+2: 0.0312
MAE T+3: 0.0401

Current price: 487.32
Tomorrow: 492.15 USD (+0.99%)
Day 2: 495.80 USD (+0.74%)
Day 3: 498.21 USD (+0.49%)

============================================================
ANALYZING NEWS SENTIMENT...
============================================================
✓ Fetched 10 articles for 'NVIDIA'
SENTIMENT SUMMARY
Total Articles Analyzed: 10
Average Market Impact Score: +5.20
📊 News sentiment score: +5.20
💡 This supports the price prediction
```

## 📊 Working with Data Sources

### Google Trends

Fetch trends data only:

```bash
python3 trends.py
```

This creates `nvda_trends.csv` with search interest data for NVIDIA-related keywords.

Customize keywords in `trends.py`:

```python
keywords = [
    "NVIDIA stock",
    "your custom keyword",
    # Add more...
]
```

### News Sentiment Analysis

Run standalone news analysis:

```bash
python3 News.py
```

This will:
1. Fetch recent news articles
2. Analyze sentiment using LLM or rule-based method
3. Generate `nvidia_news_sentiment.csv`

Customize in `News.py`:

Edit `trends.py` to modify the keyword list:

```python
keywords = [
    "NVIDIA stock",
    "your custom keyword",
    # Add more...
]
```

## Configuration Options

### Change Stock Ticker

In `main.py`, modify:

```python
ticker = "NVDA"  # Change to "AAPL", "MSFT", etc.
```

### Adjust Date Range

```python
data = yf.download(
    ticker,
    start="2020-01-01",  # Your start date
    end="2025-01-01",    # Your end date
    interval="1d"
)
```

### Model Hyperparameters

Fine-tune LightGBM in `train_model()`:

```python
model = LGBMRegressor(
    n_estimators=400,      # Number of trees
    learning_rate=0.03,    # Learning step size
    max_depth=6,           # Tree depth
    # ... adjust as needed
)
```

## Troubleshooting

### Google Trends Rate Limiting

If you see `429 error`, the script will automatically retry with exponential backoff. Wait times:
- Retry 1: 60 seconds
- Retry 2: 120 seconds
- Retry 3: 180 seconds
- Retry 4: 240 seconds
- Retry 5: 300 seconds

### Missing Dependencies

```bash
# Install individually if batch install fails
pip install yfinance
pip install lightgbm
pip install pytrends
```

### Data Download Issues

If `yfinance` fails:
- Check your internet connection
- Verify the ticker symbol is valid
- Try a different date range

## Next Steps

1. **Experiment**: Try different tickers (AAPL, TSLA, GOOGL)
2. **Optimize**: Tune hyperparameters for better accuracy
3. **Visualize**: Add matplotlib/plotly for charts
4. **Expand**: Integrate trends data into feature set
5. **Deploy**: Build a Flask/FastAPI web interface

## Tips

- **Data Quality**: More historical data generally improves predictions
- **Feature Engineering**: Try adding more technical indicators
- **Cross-Validation**: Implement time-series cross-validation for robust evaluation
- **Ensemble Models**: Combine multiple model predictions

## Additional Resources

- [yfinance Documentation](https://pypi.org/project/yfinance/)
- [LightGBM Guide](https://lightgbm.readthedocs.io/)
- [Google Trends API](https://pypi.org/project/pytrends/)

## Support

Found a bug or have questions?
- Open an issue on GitHub
- Check existing issues for solutions
- Read the [README.md](README.md) for project overview

---

Happy Predicting! 
