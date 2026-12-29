# Stock Price Prediction

A Streamlit app that predicts the next trading day's price for any stock ticker, and checks whether machine learning does better than a simple guess.

![The app after predicting AAPL](docs/screenshot.png)

## What it does

- Downloads daily prices since April 2016 from Yahoo Finance
- Predicts the next closing price with three models and their average
- Predicts whether the price will go up or down, with a confidence score
- Compares basic price and volume data against technical indicators
- Shows charts of prices, indicators, errors and feature importance
- Saves each run's scores in SQLite

## How it works

1. **Features:** calculates moving averages, daily return, volatility, RSI, MACD and Bollinger Bands. K-Means groups days into three market regimes.
2. **Models:** Linear Regression, Random Forest and Gradient Boosting predict the next day's return, which is turned into a price. A Random Forest classifier predicts up or down.
3. **Testing:** trains on the oldest 80% of days and tests on the newest 20%, so the models never see the future. Walk-forward validation repeats this over five time periods.
4. **Baseline:** every model is compared to guessing that tomorrow's price will be the same as today's.

## Results

Average error in dollars (MAE) on the newest 20% of days, run on December 29, 2026. Lower is better.

| Stock | Baseline | Best model, basic features | Best model, with indicators | Up/down accuracy |
| --- | --- | --- | --- | --- |
| AAPL | $3.19 | $3.19 (Random Forest) | $3.21 (Random Forest) | 52.1% |
| TSLA | $9.29 | $9.39 (Linear Regression) | $9.46 (Linear Regression) | 51.1% |
| SPY | $4.76 | $4.93 (Random Forest) | $5.07 (Linear Regression) | 49.1% |

**What I found:** no model clearly beat the baseline, and adding technical indicators made the predictions slightly worse. Up/down accuracy was close to a coin flip. This shows how hard it is to predict daily prices from past prices alone, and why a baseline matters: without one, a $3 error on AAPL would look impressive.

The full tables are in [`Results`](Results).

## Built with

Python, Streamlit, scikit-learn, pandas, NumPy, Matplotlib, SQLite, yfinance

## Run it yourself

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run App/app.py
```

To recreate the results tables:

```bash
python Experiments/run_research_results.py
```

## Project structure

```
App/                  Streamlit page and charts
Database/             downloads prices, saves model scores
FeatureEngineering/   technical indicators and market regimes
ML_Models/            training, testing and predictions
Experiments/          runs the comparison on AAPL, TSLA and SPY
Results/              saved results tables
```

## Limitations

- Only uses past prices and volume, not news or earnings
- If you run it while the market is open, the newest day isn't finished yet
- Built for learning, not for making trades
