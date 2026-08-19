
# Stock Price Forecasting — AAPL (LSTM/GRU/ARIMA)

Objective: Forecast Apple's next-day closing price using deep learning (LSTM, GRU) benchmarked against a classical ARIMA baseline, trained on 5 years of S&P 500 historical data.

Dataset: S&P 500 Stock Data (Kaggle, 2013–2018), filtered to AAPL.

Approach:

Engineered technical indicators (7-day/21-day moving averages, RSI, volatility, Bollinger Bands) as model features
Built chronological (non-shuffled) train/test split with scaler fit on training data only, to avoid data leakage
Created 60-day sliding window sequences for sequential model input
Trained and compared three models: stacked LSTM (with Dropout), GRU, and ARIMA(5,1,0) as a statistical baseline
Evaluated using RMSE, MAE, and MAPE; generated a 7-day recursive future price forecast

Key techniques: Time series regression, feature engineering, sequence modeling, EarlyStopping, deep learning architecture comparison (LSTM vs GRU vs classical baseline).

Tools: Python, Pandas, NumPy, scikit-learn, TensorFlow/Keras, statsmodels (ARIMA), Matplotlib, Seaborn.

Note: run the notebook to populate final RMSE/MAE/MAPE comparison values before publishing — placeholders are currently blank.
