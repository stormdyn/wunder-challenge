# solution.py
import numpy as np
import pandas as pd
import os
import joblib

class DataPoint:
    def __init__(self, seq_ix, state, need_prediction):
        self.seq_ix = seq_ix
        self.state = state
        self.need_prediction = need_prediction

class PredictionModel:
    def __init__(self):
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, "models", "mlp_distilled_engineered.npz")
        scaler_path = os.path.join(base_dir, "models", "feature_scaler.joblib")
        
        data = np.load(model_path)
        self.scaler = joblib.load(scaler_path)
        
        self.W1 = data['W1'].astype(np.float32)
        self.b1 = data['b1'].astype(np.float32)
        self.W2 = data['W2'].astype(np.float32)
        self.b2 = data['b2'].astype(np.float32)
        self.W3 = data['W3'].astype(np.float32)
        self.b3 = data['b3'].astype(np.float32)

        self.W = 20
        self.current_seq_ix = None
        self.history = None

    def _engineer_features(self, history_window):
        df = pd.DataFrame(history_window)
        out = [df.values]
        out.append(df.diff().fillna(0).values)
        out.append(df.rolling(window=5, min_periods=1).mean().values)
        out.append(df.rolling(window=20, min_periods=1).mean().values)
        return np.concatenate(out, axis=1)

    def relu(self, x):
        return np.maximum(0, x)

    def predict(self, data_point: DataPoint) -> np.ndarray | None:
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.history = []

        self.history.append(data_point.state.copy())
        if len(self.history) > self.W + 5:
            self.history.pop(0)

        if not data_point.need_prediction:
            return None

        if len(self.history) < self.W:
            return data_point.state.copy()

        recent_history = self.history[-self.W:]
        
        # 1. Create engineered features, shape is (20, 128)
        engineered_features = self._engineer_features(recent_history)
        
        # 2. Scale the features (scaler expects shape (n_samples, n_features))
        scaled_features = self.scaler.transform(engineered_features)
        
        # 3. Flatten the SCALED features for the MLP input
        model_input = scaled_features.flatten().astype(np.float32)

        # 4. Run the forward pass
        h1 = self.relu(model_input @ self.W1 + self.b1)
        h2 = self.relu(h1 @ self.W2 + self.b2)
        pred = h2 @ self.W3 + self.b3
        
        return pred