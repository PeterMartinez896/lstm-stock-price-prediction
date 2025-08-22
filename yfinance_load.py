import yfinance as yf

#create a new file that contains OHLCV values of S&P500 over the last 5 years
data = yf.download("^GSPC", start="2025-07-26", end="2025-08-10")
data.to_csv("sp_data_predict.csv")
