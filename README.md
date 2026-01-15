# ML CodeFest - Stock Price Prediction

A machine learning project that predicts NVIDIA (NVDA) stock prices using LightGBM regression models and Google Trends data.

## Overview

This project uses historical stock price data and Google Trends sentiment to forecast NVDA stock prices for the next 1-3 days. The model leverages technical indicators like moving averages, volatility metrics, and price returns to make predictions.

## Features

- **Multi-horizon Forecasting**: Predicts stock prices for T+1, T+2, and T+3 days
- **Technical Indicators**: Uses moving averages, volatility, and return-based features
- **LightGBM Models**: Fast and accurate gradient boosting for time series prediction
- **Google Trends Integration**: Tracks search interest for NVIDIA-related keywords
- **Performance Metrics**: Evaluates models using Mean Absolute Error (MAE)

## Project Structure

```
ML_Codefest/
├── main.py           # Main prediction pipeline
├── trends.py         # Google Trends data fetcher
├── README.md         # This file
└── QUICKSTART.md     # Quick setup guide
```

## Technologies

- **Python 3.x**
- **yfinance**: Stock data retrieval
- **LightGBM**: Gradient boosting framework
- **pandas**: Data manipulation
- **scikit-learn**: Model evaluation
- **pytrends**: Google Trends API wrapper

## Model Details

### Features Used
- OHLC (Open, High, Low, Close) prices
- Trading Volume
- Price returns (1, 3, 5-day periods)
- Volatility indicators (5, 10-day rolling std)
- Moving averages (5, 10, 20-day)

### Training Configuration
- **Model**: LGBMRegressor
- **Estimators**: 400
- **Learning Rate**: 0.03
- **Max Depth**: 6
- **Train/Test Split**: 80/20

### Prediction Targets
- `target_t1`: Next day return
- `target_t2`: 2-day ahead return
- `target_t3`: 3-day ahead return

## Google Trends Keywords

The `trends.py` module tracks these keywords:
- NVIDIA stock, NVDA
- AI chips, GPU shortage
- Data center AI
- NVDA earnings
- H100, A100 (GPU models)
- Google AI

## Performance

The model outputs Mean Absolute Error (MAE) for each prediction horizon:
- **T+1 (Next Day)**: Lowest MAE, most accurate
- **T+2 (Day 2)**: Moderate accuracy
- **T+3 (Day 3)**: Higher uncertainty

## Usage

See [QUICKSTART.md](QUICKSTART.md) for detailed setup and usage instructions.

## Disclaimer

This project is for educational purposes only. Not financial advice. Past performance does not guarantee future results.

## License

MIT License - feel free to use and modify for your projects.

## Contributing

Contributions welcome! Feel free to submit issues or pull requests.

---

**Built for ML CodeFest** 🚀
