# train_mlp_distilled.py
import numpy as np
import tensorflow as tf
import os
import joblib

# --- Load the unscaled dataset and the scaler ---
print("?? Loading distillation data and scaler...")
X_unscaled_flat = np.load("models/distill_X_engineered.npy")
Y = np.load("models/distill_Y_engineered.npy")
scaler = joblib.load("models/feature_scaler.joblib")

# --- Reshape, Scale, and Reshape Back ---
W = 20
N_features_engineered = scaler.n_features_in_
num_samples = X_unscaled_flat.shape[0]

X_unscaled_windowed = X_unscaled_flat.reshape(num_samples * W, N_features_engineered)
X_scaled_windowed = scaler.transform(X_unscaled_windowed)
X_scaled_for_mlp = X_scaled_windowed.reshape(num_samples, W * N_features_engineered)
print("? MLP input data scaled successfully.")

# --- Define and Train MLP with TensorFlow/Keras ---
N_original_features = Y.shape[1]

mlp_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(W * N_features_engineered,)),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(N_original_features) # Output layer
])

mlp_model.compile(optimizer='adam', loss='mse')

early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)

print("\n?? Training MLP 'student' model with TensorFlow/Keras (on GPU)...")
mlp_model.fit(
    X_scaled_for_mlp, Y,
    epochs=30, # More epochs, but early stopping will handle it
    batch_size=1024, # Very large batch size for speed
    validation_split=0.1,
    callbacks=[early_stopping_cb],
    verbose=1
)

# --- Manually Extract Weights and Save for Submission ---
print("\n?? Extracting weights from trained Keras model...")
W1, b1 = mlp_model.layers[0].get_weights()
W2, b2 = mlp_model.layers[1].get_weights()
W3, b3 = mlp_model.layers[2].get_weights()

np.savez_compressed(
    "models/mlp_distilled_engineered.npz",
    W1=W1.astype(np.float16),
    b1=b1.astype(np.float16),
    W2=W2.astype(np.float16),
    b2=b2.astype(np.float16),
    W3=W3.astype(np.float16),
    b3=b3.astype(np.float16)
)
print("? Distilled MLP weights saved in the required .npz format.")