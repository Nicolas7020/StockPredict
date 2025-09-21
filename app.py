from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import sys
import os
import matplotlib
matplotlib.use('Agg')  # Set the backend to 'Agg' before importing pyplot
import matplotlib.pyplot as plt
import io
import base64

# Add your model imports here
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
from datetime import datetime, timedelta
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

class StockDataCollector:
    def __init__(self, symbol='GOOG', period='5y'):
        self.symbol = symbol
        self.period = period
        self.data = None

    def fetch_data(self):
        """Fetch stock data from Yahoo Finance"""
        try:
            print(f"Fetching {self.symbol} data for {self.period}...")
            stock = yf.Ticker(self.symbol)
            self.data = stock.history(period=self.period)
            print(f"Data fetched successfully! Shape: {self.data.shape}")
            return self.data
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None

    def display_info(self):
        """Display basic information about the dataset"""
        if self.data is not None:
            print("\n" + "="*50)
            print("DATASET INFORMATION")
            print("="*50)
            print(f"Dataset shape: {self.data.shape}")
            print(f"Date range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            print(f"Columns: {list(self.data.columns)}")
            print("\nFirst 5 rows:")
            print(self.data.head())
            print("\nLast 5 rows:")
            print(self.data.tail())
            print("\nBasic statistics:")
            print(self.data.describe())

    def plot_data(self):
        """Plot the stock data"""
        if self.data is not None:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Close price
            axes[0,0].plot(self.data.index, self.data['Close'])
            axes[0,0].set_title(f'{self.symbol} - Close Price')
            axes[0,0].set_ylabel('Price ($)')

            # Volume
            axes[0,1].plot(self.data.index, self.data['Volume'])
            axes[0,1].set_title(f'{self.symbol} - Volume')
            axes[0,1].set_ylabel('Volume')

            # High-Low spread
            axes[1,0].plot(self.data.index, self.data['High'] - self.data['Low'])
            axes[1,0].set_title(f'{self.symbol} - Daily High-Low Spread')
            axes[1,0].set_ylabel('Price Spread ($)')

            # Moving averages
            self.data['MA20'] = self.data['Close'].rolling(window=20).mean()
            self.data['MA50'] = self.data['Close'].rolling(window=50).mean()
            axes[1,1].plot(self.data.index, self.data['Close'], label='Close', alpha=0.7)
            axes[1,1].plot(self.data.index, self.data['MA20'], label='MA20', alpha=0.8)
            axes[1,1].plot(self.data.index, self.data['MA50'], label='MA50', alpha=0.8)
            axes[1,1].set_title(f'{self.symbol} - Moving Averages')
            axes[1,1].set_ylabel('Price ($)')
            axes[1,1].legend()

            plt.tight_layout()
            plt.show()

# Initialize data collector
collector = StockDataCollector('GOOG', '5y')
stock_data = collector.fetch_data()
collector.display_info()
collector.plot_data()

# =============================================================================
# PART 3: DATA PREPROCESSING AND FEATURE ENGINEERING
# =============================================================================

class StockDataPreprocessor:
    def __init__(self, data):
        self.data = data.copy()
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaled_data = None
        self.feature_columns = ['Close', 'High', 'Low', 'Open', 'Volume']

    def create_features(self):
        """Create additional technical indicators"""
        print("Creating technical features...")

        # Moving averages
        self.data['MA5'] = self.data['Close'].rolling(window=5).mean()
        self.data['MA10'] = self.data['Close'].rolling(window=10).mean()
        self.data['MA20'] = self.data['Close'].rolling(window=20).mean()

        # Price changes
        self.data['Price_Change'] = self.data['Close'].pct_change()
        self.data['High_Low_Pct'] = (self.data['High'] - self.data['Low']) / self.data['Close']

        # Volatility (rolling standard deviation)
        self.data['Volatility'] = self.data['Close'].rolling(window=10).std()

        # RSI (Relative Strength Index)
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        self.data['RSI'] = 100 - (100 / (1 + rs))

        # Update feature columns
        self.feature_columns = ['Close', 'High', 'Low', 'Open', 'Volume',
                               'MA5', 'MA10', 'MA20', 'Price_Change',
                               'High_Low_Pct', 'Volatility', 'RSI']

        # Remove NaN values
        self.data = self.data.dropna()
        print(f"Data shape after feature creation: {self.data.shape}")

    def normalize_data(self):
        """Normalize the data using MinMaxScaler"""
        print("Normalizing data...")

        # Select features for scaling
        feature_data = self.data[self.feature_columns].values

        # Fit and transform the data
        self.scaled_data = self.scaler.fit_transform(feature_data)

        print(f"Scaled data shape: {self.scaled_data.shape}")
        print("Data normalization completed!")

        return self.scaled_data

    def create_sequences(self, look_back=60):
        """Create sequences for LSTM training"""
        print(f"Creating sequences with look_back period: {look_back}")

        X, y = [], []

        for i in range(look_back, len(self.scaled_data)):
            # Use all features for X
            X.append(self.scaled_data[i-look_back:i])
            # Use only Close price for y (index 0)
            y.append(self.scaled_data[i, 0])

        X, y = np.array(X), np.array(y)

        print(f"Sequence shapes - X: {X.shape}, y: {y.shape}")
        return X, y

    def train_test_split(self, X, y, train_size=0.8):
        """Split data into training and testing sets based on time (chronological order)"""
        # Data is already sorted by date, so just split sequentially
        split_index = int(len(X) * train_size)

        X_train, X_test = X[:split_index], X[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]

        print(f"Training set - X: {X_train.shape}, y: {y_train.shape}")
        print(f"Testing set - X: {X_test.shape}, y: {y_test.shape}")

        return X_train, X_test, y_train, y_test

# Initialize preprocessor
preprocessor = StockDataPreprocessor(stock_data)
preprocessor.create_features()
scaled_data = preprocessor.normalize_data()

# Create sequences
look_back = 60
X, y = preprocessor.create_sequences(look_back)

# Split data
X_train, X_test, y_train, y_test = preprocessor.train_test_split(X, y)

print("\nPreprocessing completed successfully!")

# =============================================================================
# PART 4: LSTM MODEL BUILDING AND TRAINING
# =============================================================================

class LSTMStockPredictor:
    def __init__(self, input_shape):
        self.model = None
        self.history = None
        self.input_shape = input_shape

    def build_model(self, lstm_units=[50, 50, 50], dropout_rate=0.2):
        """Build LSTM model architecture"""
        print("Building LSTM model...")

        self.model = Sequential()

        # First LSTM layer
        self.model.add(LSTM(units=lstm_units[0],
                           return_sequences=True,
                           input_shape=self.input_shape))
        self.model.add(Dropout(dropout_rate))

        # Second LSTM layer
        self.model.add(LSTM(units=lstm_units[1],
                           return_sequences=True))
        self.model.add(Dropout(dropout_rate))

        # Third LSTM layer
        self.model.add(LSTM(units=lstm_units[2],
                           return_sequences=False))
        self.model.add(Dropout(dropout_rate))

        # Dense layers
        self.model.add(Dense(units=25))
        self.model.add(Dense(units=1))

        # Compile model
        self.model.compile(optimizer=Adam(learning_rate=0.001),
                          loss='mean_squared_error',
                          metrics=['mae'])

        print("Model architecture:")
        self.model.summary()

    def train_model(self, X_train, y_train, X_test, y_test,
                   epochs=100, batch_size=32, validation_split=0.2):
        """Train the LSTM model"""
        print("Training LSTM model...")

        # Callbacks
        early_stopping = EarlyStopping(monitor='val_loss',
                                     patience=15,
                                     restore_best_weights=True)

        reduce_lr = ReduceLROnPlateau(monitor='val_loss',
                                    factor=0.2,
                                    patience=10,
                                    min_lr=0.0001)

        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )

        print("Model training completed!")

    def plot_training_history(self, return_image=False):
        """Plot training history. If return_image=True, return base64 PNG images."""
        if self.history is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

            # Loss plot
            ax1.plot(self.history.history['loss'], label='Training Loss')
            ax1.plot(self.history.history['val_loss'], label='Validation Loss')
            ax1.set_title('Model Loss')
            ax1.set_ylabel('Loss')
            ax1.set_xlabel('Epoch')
            ax1.legend()

            # MAE plot
            ax2.plot(self.history.history['mae'], label='Training MAE')
            ax2.plot(self.history.history['val_mae'], label='Validation MAE')
            ax2.set_title('Model MAE')
            ax2.set_ylabel('MAE')
            ax2.set_xlabel('Epoch')
            ax2.legend()

            plt.tight_layout()
            if return_image:
                buf = io.BytesIO()
                plt.savefig(buf, format='png')
                buf.seek(0)
                img_base64 = base64.b64encode(buf.read()).decode('utf-8')
                plt.close(fig)
                return img_base64
            else:
                plt.show()

# Initialize and build model
input_shape = (X_train.shape[1], X_train.shape[2])
lstm_model = LSTMStockPredictor(input_shape)
lstm_model.build_model()

# Train model
lstm_model.train_model(X_train, y_train, X_test, y_test, epochs=50)
lstm_model.plot_training_history()

# =============================================================================
# PART 5: MODEL EVALUATION AND PREDICTIONS
# =============================================================================

class ModelEvaluator:
    def __init__(self, model, scaler, preprocessor):
        self.model = model
        self.scaler = scaler
        self.preprocessor = preprocessor

    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        print("Evaluating model performance...")

        # Make predictions
        predictions = self.model.predict(X_test)

        # Inverse transform predictions and actual values
        # Create dummy array with same features for inverse transform
        dummy_features = np.zeros((len(predictions), len(self.preprocessor.feature_columns)))
        dummy_features[:, 0] = predictions.flatten()
        predictions_rescaled = self.scaler.inverse_transform(dummy_features)[:, 0]

        dummy_features_actual = np.zeros((len(y_test), len(self.preprocessor.feature_columns)))
        dummy_features_actual[:, 0] = y_test
        y_test_rescaled = self.scaler.inverse_transform(dummy_features_actual)[:, 0]

        # Calculate metrics
        mse = mean_squared_error(y_test_rescaled, predictions_rescaled)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_rescaled, predictions_rescaled)
        mape = np.mean(np.abs((y_test_rescaled - predictions_rescaled) / y_test_rescaled)) * 100

        print(f"Model Performance Metrics:")
        print(f"MSE: {mse:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"MAPE: {mape:.2f}%")

        return predictions_rescaled, y_test_rescaled

    def plot_predictions(self, predictions, actual, title="Stock Price Predictions", return_image=False):
        """Plot predictions vs actual values. If return_image=True, return base64 PNG image."""
        plt.figure(figsize=(15, 8))
        plt.plot(actual, label='Actual Price', color='blue', alpha=0.7)
        plt.plot(predictions, label='Predicted Price', color='red', alpha=0.7)
        plt.title(title)
        plt.xlabel('Time')
        plt.ylabel('Stock Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if return_image:
            buf = io.BytesIO()
            plt.savefig(buf, format='png')
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()
            return img_base64
        else:
            plt.show()

    def predict_future(self, days=30):
        """Predict future stock prices"""
        print(f"Predicting stock prices for next {days} days...")

        # Get the last sequence from scaled data
        last_sequence = self.preprocessor.scaled_data[-60:].reshape(1, 60, -1)
        future_predictions = []

        for _ in range(days):
            # Predict next value
            next_pred = self.model.predict(last_sequence, verbose=0)
            future_predictions.append(next_pred[0, 0])

            # Create new sequence with prediction
            # Update only the Close price (index 0) in the new row
            new_row = last_sequence[0, -1, :].copy()
            new_row[0] = next_pred[0, 0]

            # Update sequence
            last_sequence = np.append(last_sequence[:, 1:, :],
                                    new_row.reshape(1, 1, -1), axis=1)

        # Inverse transform predictions
        dummy_features = np.zeros((len(future_predictions), len(self.preprocessor.feature_columns)))
        dummy_features[:, 0] = future_predictions
        future_predictions_rescaled = self.scaler.inverse_transform(dummy_features)[:, 0]

        # Create future dates
        last_date = self.preprocessor.data.index[-1]
        future_dates = [last_date + timedelta(days=i+1) for i in range(days)]

        # Create results dataframe
        future_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Price': future_predictions_rescaled
        })

        print(f"Future predictions completed!")
        print("\nNext {days} days predictions:")
        print(future_df.head(10))

        return future_df

    def plot_future_predictions(self, future_df, historical_days=100):
        """Plot future predictions with historical data"""
        # Get recent historical data
        recent_data = self.preprocessor.data.tail(historical_days)

        plt.figure(figsize=(15, 8))

        # Plot historical data
        plt.plot(recent_data.index, recent_data['Close'],
                label='Historical Price', color='blue', alpha=0.7)

        # Plot future predictions
        plt.plot(future_df['Date'], future_df['Predicted_Price'],
                label='Future Predictions', color='red', alpha=0.7, marker='o', markersize=3)

        # Add vertical line to separate historical and predicted
        plt.axvline(x=recent_data.index[-1], color='green',
                   linestyle='--', alpha=0.5, label='Prediction Start')

        plt.title('Stock Price Prediction - Historical vs Future')
        plt.xlabel('Date')
        plt.ylabel('Stock Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

# Initialize evaluator
evaluator = ModelEvaluator(lstm_model.model, preprocessor.scaler, preprocessor)

# Evaluate model
predictions, actual = evaluator.evaluate_model(X_test, y_test)
evaluator.plot_predictions(predictions, actual)

# Predict future prices
future_30_days = evaluator.predict_future(days=30)
evaluator.plot_future_predictions(future_30_days)

future_60_days = evaluator.predict_future(days=60)
evaluator.plot_future_predictions(future_60_days)

# =============================================================================
# PART 6: WEB-READY PREDICTION FUNCTION
# =============================================================================

def find_best_epoch(X_train, y_train, X_test, y_test, input_shape, epoch_options=[20, 30, 40, 50], look_back=60):
    """
    Try different epoch values, compare results, and return the best epoch and its metrics.
    """
    best_rmse = float('inf')
    best_epoch = None
    best_model = None
    best_history = None
    best_metrics = None

    results = []

    for epochs in epoch_options:
        print(f"\nTraining with {epochs} epochs...")
        model = LSTMStockPredictor(input_shape)
        model.build_model()
        model.train_model(X_train, y_train, X_test, y_test, epochs=epochs)
        evaluator = ModelEvaluator(model.model, preprocessor.scaler, preprocessor)
        predictions, actual = evaluator.evaluate_model(X_test, y_test)
        mse = mean_squared_error(actual, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual, predictions)
        mape = np.mean(np.abs((actual - predictions) / actual)) * 100

        results.append({
            "epochs": epochs,
            "rmse": rmse,
            "mae": mae,
            "mape": mape
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_epoch = epochs
            best_model = model
            best_history = model.history
            best_metrics = {"rmse": rmse, "mae": mae, "mape": mape}

    print("\nEpoch comparison results:")
    for r in results:
        print(f"Epochs: {r['epochs']}, RMSE: {r['rmse']:.2f}, MAE: {r['mae']:.2f}, MAPE: {r['mape']:.2f}%")

    print(f"\nBest epoch: {best_epoch} (RMSE: {best_rmse:.2f})")
    return best_epoch, best_model, best_history, best_metrics, results

def predict_stock_price(symbol='GOOG', prediction_days=30, look_back=60, epoch_options=[20, 30, 40, 50]):
    """
    Web-ready function to predict stock prices
    Now supports custom look_back and tries several epoch values.
    """
    try:
        print(f"Starting prediction for {symbol} - {prediction_days} days, look_back={look_back}")

        # Step 1: Collect Data
        collector = StockDataCollector(symbol, '5y')
        stock_data = collector.fetch_data()

        if stock_data is None:
            return {"error": "Failed to fetch stock data"}

        # Step 2: Preprocess Data
        preprocessor = StockDataPreprocessor(stock_data)
        preprocessor.create_features()
        scaled_data = preprocessor.normalize_data()

        # Step 3: Create Sequences
        X, y = preprocessor.create_sequences(look_back)
        X_train, X_test, y_train, y_test = preprocessor.train_test_split(X, y)

        # Step 4: Find best epoch/model
        input_shape = (X_train.shape[1], X_train.shape[2])
        best_epoch, best_model, best_history, best_metrics, epoch_results = find_best_epoch(
            X_train, y_train, X_test, y_test, input_shape, epoch_options=epoch_options, look_back=look_back
        )

        # Step 5: Make Predictions with best model
        evaluator = ModelEvaluator(best_model.model, preprocessor.scaler, preprocessor)
        predictions, actual = evaluator.evaluate_model(X_test, y_test)

        # Generate images as base64
        loss_mae_img = best_model.plot_training_history(return_image=True)
        pred_img = evaluator.plot_predictions(predictions, actual, return_image=True)

        # Predict future
        future_df = evaluator.predict_future(days=prediction_days)

        # Prepare results
        results = {
            "symbol": symbol,
            "prediction_days": prediction_days,
            "current_price": float(stock_data['Close'].iloc[-1]),
            "predictions": {
                "dates": future_df['Date'].dt.strftime('%Y-%m-%d').tolist(),
                "prices": future_df['Predicted_Price'].round(2).tolist()
            },
            "metrics": {
                "rmse": round(best_metrics["rmse"], 2),
                "mae": round(best_metrics["mae"], 2),
                "mape": round(best_metrics["mape"], 2)
            },
            "historical_data": {
                "dates": stock_data.tail(look_back).index.strftime('%Y-%m-%d').tolist(),
                "prices": stock_data.tail(look_back)['Close'].round(2).tolist()
            },
            "epoch_comparison": [
                {
                    "epochs": r["epochs"],
                    "rmse": round(r["rmse"], 2),
                    "mae": round(r["mae"], 2),
                    "mape": round(r["mape"], 2)
                } for r in epoch_results
            ],
            "best_epoch": best_epoch,
            "look_back": look_back,
            "status": "success",
            "loss_mae_image_base64": loss_mae_img,
            "prediction_image_base64": pred_img
        }

        print(f"Prediction completed successfully!")
        return results

    except Exception as e:
        print(f"Error in prediction: {e}")
        return {"error": str(e), "status": "failed"}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        symbol = data.get('symbol', 'GOOG')
        days = int(data.get('days', 30))
        look_back = int(data.get('look_back', 60))
        # Optionally allow user to specify epoch options
        epoch_options = data.get('epoch_options', [20, 30, 40, 50])
        if isinstance(epoch_options, str):
            # If sent as comma-separated string
            epoch_options = [int(e.strip()) for e in epoch_options.split(',') if e.strip().isdigit()]

        print(f"Received request: {symbol}, {days} days, look_back={look_back}, epoch_options={epoch_options}")

        # Use your predict_stock_price function
        result = predict_stock_price(symbol, days, look_back, epoch_options)

        return jsonify(result)

    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({
            "error": str(e),
            "status": "failed"
        }), 500
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)