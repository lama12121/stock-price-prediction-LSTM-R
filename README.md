# Stock Price Prediction using LSTM in R

This project uses LSTM (Long Short-Term Memory) neural networks in R to predict Apple stock prices using historical closing prices.

## 📦 Tools & Libraries
- R
- Keras
- TensorFlow
- Quantmod

## 📈 Demo Output

![prediction plot](screenshot.png)

## 🧠 Model
The model is trained using 60 timesteps and consists of stacked LSTM layers with dense output.

## 🔗 Data
Data is retrieved from Yahoo Finance using `quantmod::getSymbols()`.
