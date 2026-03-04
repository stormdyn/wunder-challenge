# generate_targets.py
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import joblib
import os

# --- Configuration for Speed ---
W = 20  # Window size
# Set to < 1.0 (e.g., 0.3) for quick experiments on a subset of data.
# Set to 1.0 for the final, full training run.
TRAINING_FRACTION = 1.0 

# --- Verify GPU is available ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"? Found {len(gpus)} Physical GPUs. TensorFlow will use the GPU.")
    except RuntimeError as e:
        print(e)
else:
    print("?? No GPU found. Teacher model training will be very slow.")

def engineer_features(sequence_df):
    """Creates new features from a sequence of states."""
    out = [sequence_df.values]
    out.append(sequence_df.diff().fillna(0).values)
    out.append(sequence_df.rolling(window=5, min_periods=1).mean().values)
    out.append(sequence_df.rolling(window=20, min_periods=1).mean().values)
    return np.concatenate(out, axis=1)

# --- Load and Process Data ---
print("?? Loading data...")
df = pd.read_parquet("datasets/train.parquet")

if TRAINING_FRACTION < 1.0:
    print(f"?? Using only {TRAINING_FRACTION*100:.0f}% of sequences for faster iteration.")
    all_seq_ids = df['seq_ix'].unique()
    sample_seq_ids = np.random.choice(all_seq_ids, size=int(len(all_seq_ids) * TRAINING_FRACTION), replace=False)
    df = df[df['seq_ix'].isin(sample_seq_ids)]

feature_cols = df.columns[3:]
N_original = len(feature_cols)
X_full, Y_full = [], []
sequences = df.groupby('seq_ix')

print("?? Engineering features and creating sequences...")
for seq_ix, seq_df in sequences:
    feature_df = seq_df[feature_cols]
    engineered_features = engineer_features(feature_df)
    for i in range(len(engineered_features) - W):
        X_window = engineered_features[i:i+W]
        Y_target = feature_df.values[i+W]
        step = seq_df['step_in_seq'].iloc[i+W-1]
        if 100 <= step < 999:
            X_full.append(X_window)
            Y_full.append(Y_target)

X_full = np.array(X_full, dtype=np.float32)
Y_full = np.array(Y_full, dtype=np.float32)
N_features_engineered = X_full.shape[2]
print(f"? Created {len(X_full)} samples.")

# --- Scaling ---
X_flat = X_full.reshape(-1, N_features_engineered)
scaler = StandardScaler()
X_scaled_flat = scaler.fit_transform(X_flat)
X_scaled = X_scaled_flat.reshape(X_full.shape)

os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/feature_scaler.joblib")
print("? Feature scaler saved.")

# --- Build and Train Bidirectional LSTM Teacher Model ---
lstm = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(W, N_features_engineered)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(96, return_sequences=True)), # Slightly smaller for speed
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(96, return_sequences=False)),
    tf.keras.layers.Dense(N_original)
])
lstm.compile(optimizer='adam', loss='mse')
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    "models/best_bilstm_teacher.weights.h5", save_best_only=True, save_weights_only=True
)
early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)

print("\n?? Training the Bidirectional LSTM 'teacher' model...")
lstm.fit(
    X_scaled, Y_full,
    epochs=20, # Higher epoch count, but early stopping will find the best
    batch_size=512, # Larger batch size for GPU speed
    validation_split=0.15,
    callbacks=[checkpoint_cb, early_stopping_cb],
    verbose=1
)

# --- Generate Distillation Targets with the BEST Model ---
print("\n?? Generating distillation targets...")
# No need to load weights if restore_best_weights=True in EarlyStopping
lstm_preds = lstm.predict(X_scaled, batch_size=1024, verbose=1) # Fast prediction

np.save("models/distill_X_engineered.npy", X_full.reshape(X_full.shape[0], -1))
np.save("models/distill_Y_engineered.npy", lstm_preds)
print("\n? Distillation targets created successfully.")