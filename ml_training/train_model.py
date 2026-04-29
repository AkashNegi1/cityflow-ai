"""
UrbanFlow ML Model Training
============================
Trains LSTM-GRU Hybrid model for traffic prediction
Using parallel architecture with PyTorch
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Configuration
CONFIG = {
    'lookback': 24,       # 24 timesteps = 6 hours (15min intervals)
    'horizon': 1,         # Predict 1 timestep ahead
    'epochs': 5,
    'batch_size': 512,
    'learning_rate': 0.001,
    'hidden_size': 32,
    'dropout': 0.2,
}

# Paths
DATA_PATH = r"C:\Users\Akash\Desktop\UrbanFlow\data\synthetic\training_data.csv"
OUTPUT_DIR = r"C:\Users\Akash\Desktop\UrbanFlow\ml-models-v2"

print("=" * 60)
print("URBANFLOW ML MODEL TRAINING")
print("=" * 60)

# ============================================================
# STEP 1: Load and Preprocess Data
# ============================================================
print("\n[1] Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"    Total records: {len(df):,}")
print(f"    Columns: {list(df.columns)}")

# Prepare features and target
feature_cols = ['hour', 'minute', 'day_of_week', 'is_weekend', 'is_peak']
target_col = 'congestion_ratio'

# Remove any NaN values
df = df.dropna()
print(f"    After cleaning: {len(df):,}")

# Sort by time
df = df.sort_values(['timestamp', 'route_id']).reset_index(drop=True)

# Sample for faster training (use every 4th record)
df = df.iloc[::4].reset_index(drop=True)
print(f"    After sampling (1/4): {len(df):,}")

# ============================================================
# STEP 2: Create Sequences
# ============================================================
print("\n[2] Creating sequences...")

def create_sequences(data, lookback, feature_cols, target_col):
    X, y = [], []
    routes = data['route_id'].unique()
    
    for route in routes:
        route_data = data[data['route_id'] == route].sort_values('timestamp')
        
        for i in range(len(route_data) - lookback):
            X.append(route_data[feature_cols].iloc[i:i+lookback].values)
            y.append(route_data[target_col].iloc[i+lookback])
    
    return np.array(X), np.array(y)

X, y = create_sequences(df, CONFIG['lookback'], feature_cols, target_col)
print(f"    X shape: {X.shape}")
print(f"    y shape: {y.shape}")

# ============================================================
# STEP 3: Split Data
# ============================================================
print("\n[3] Splitting data...")
split_idx = int(0.85 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
print(f"    Train: {X_train.shape[0]:,}, Test: {X_test.shape[0]:,}")

# ============================================================
# STEP 4: Scale Data
# ============================================================
print("\n[4] Scaling data...")
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
X_test_scaled = scaler_X.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

# Convert to tensors
X_train_t = torch.FloatTensor(X_train_scaled).to(device)
y_train_t = torch.FloatTensor(y_train_scaled).to(device)
X_test_t = torch.FloatTensor(X_test_scaled).to(device)
y_test_t = torch.FloatTensor(y_test_scaled).to(device)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)

# ============================================================
# STEP 5: Define Models
# ============================================================

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                         batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                         batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1])

class LSTMGRUHybrid(nn.Module):
    """Parallel LSTM-GRU Hybrid"""
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        # LSTM branch
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout)
        # GRU branch
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                        batch_first=True, dropout=dropout)
        # Combined FC
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, x):
        # Get outputs from both branches
        _, (lstm_h, _) = self.lstm(x)
        _, gru_h = self.gru(x)
        # Concatenate last hidden states
        combined = torch.cat([lstm_h[-1], gru_h[-1]], dim=1)
        return self.fc(combined)

# ============================================================
# STEP 6: Training Function
# ============================================================

def train_model(model, train_loader, X_test, y_test, epochs, lr, model_name):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    best_state = None
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_test)
            val_loss = criterion(val_pred, y_test).item()
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = model.state_dict().copy()
        
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs} - Train: {train_loss:.6f}, Val: {val_loss:.6f}")
    
    model.load_state_dict(best_state)
    return model, history

# ============================================================
# STEP 7: Train All Models
# ============================================================
print("\n[5] Training models...")

input_size = X_train.shape[-1]  # Number of features

# Only train LSTM-GRU Hybrid
results = {}

print(f"\n>>> Training LSTM-GRU-Hybrid...")
model = LSTMGRUHybrid(
    input_size, CONFIG['hidden_size'], 
    2, CONFIG['dropout']
).to(device)

trained_model, history = train_model(
    model, train_loader, X_test_t, y_test_t,
    CONFIG['epochs'], CONFIG['learning_rate'], "LSTM-GRU-Hybrid"
)

# Evaluate
trained_model.eval()
with torch.no_grad():
    pred = trained_model(X_test_t).cpu().numpy()  # Shape: (n, 1)
    actual = y_test_t.cpu().numpy()  # Use scaled test targets, shape: (n, 1)

pred_inv = scaler_y.inverse_transform(pred.reshape(-1, 1)).flatten()
actual_inv = scaler_y.inverse_transform(actual.reshape(-1, 1)).flatten()

mae = mean_absolute_error(actual_inv, pred_inv)
rmse = np.sqrt(mean_squared_error(actual_inv, pred_inv))
r2 = r2_score(actual_inv, pred_inv)

results['LSTM-GRU-Hybrid'] = {'mae': mae, 'rmse': rmse, 'r2': r2}

# Save model - always save with same name
torch.save(trained_model.state_dict(), 
          os.path.join(OUTPUT_DIR, 'lstm_gru_hybrid_model.pt'))

print(f"    LSTM-GRU-Hybrid - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

# ============================================================
# STEP 8: Save Results
# ============================================================
print("\n[6] Saving results...")

# Save metrics
with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

# Save scalers
import pickle
with open(os.path.join(OUTPUT_DIR, 'scalers.pkl'), 'wb') as f:
    pickle.dump({'X': scaler_X, 'y': scaler_y}, f)

# Save config
with open(os.path.join(OUTPUT_DIR, 'config.json'), 'w') as f:
    json.dump(CONFIG, f, indent=2)

print(f"\nModel files saved to: {OUTPUT_DIR}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print("\nFinal Results:")
print("-" * 40)
for model_name, metrics in results.items():
    print(f"{model_name}: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f}")
print("-" * 40)