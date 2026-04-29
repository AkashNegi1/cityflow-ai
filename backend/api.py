import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pickle
from datetime import datetime, timedelta

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 1. EXACT PYTORCH ARCHITECTURE
# ==========================================
class LSTMGRUHybrid(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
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
        _, (lstm_h, _) = self.lstm(x)
        _, gru_h = self.gru(x)
        combined = torch.cat([lstm_h[-1], gru_h[-1]], dim=1)
        return self.fc(combined)

# ==========================================
# 2. LOAD MODEL AND SCALERS
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Booting Engine on: {device}")

# NOTE: Update these paths to where your files are actually saved!
MODEL_PATH = 'lstm_gru_hybrid_model.pt'
SCALER_PATH = 'scalers.pkl'

# Initialize model
try:
    model = LSTMGRUHybrid(input_size=5, hidden_size=32, num_layers=2, dropout=0.2).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    with open(SCALER_PATH, 'rb') as f:
        scalers = pickle.load(f)
        scaler_X = scalers['X']
        scaler_y = scalers['y']
    print("✅ Model and Scalers loaded successfully!")
except Exception as e:
    print(f"⚠️ Warning: Model/Scalers not found or failed to load. Using fallback logic. Error: {e}")
    model = None

# ==========================================
# 3. ROUTE LOGIC (The Hackathon Magic)
# ==========================================
# Since the model only knows "time", we use this dictionary to give 
# different Chandigarh routes unique physical characteristics.
ROUTE_MULTIPLIERS = {
    "severe": 1.2,    # e.g., Madhya Marg
    "high": 1.0,      # e.g., Dakshin Marg
    "medium": 0.7,    # e.g., Jan Marg
    "low": 0.4,       # e.g., Sarovar Path
    "variable": 0.8
}

class TrafficQuery(BaseModel):
    route_id: str
    time: str
    base_traffic: str = "high" # Passed from React map

@app.post("/predict")
def predict_traffic(query: TrafficQuery):
    print(f"Predicting {query.route_id} at {query.time}")
    
    # --- A. Failsafe if model didn't load ---
    if model is None:
        fake_score = 0.85 if "08" in query.time or "17" in query.time else 0.30
        return {"route_id": query.route_id, "predicted_congestion": fake_score, "status": "Severe" if fake_score > 0.7 else "Normal"}

    # --- B. Generate 24-timestep sequence for the requested time ---
    target_time = datetime.strptime(query.time, "%H:%M")
    
    sequence = []
    # Go backwards 24 steps (15 min intervals)
    for i in range(24, 0, -1):
        step_time = target_time - timedelta(minutes=15 * i)
        
        hour = step_time.hour
        minute = step_time.minute
        day_of_week = 2 # Hardcode to Wednesday for demo purposes
        is_weekend = 0
        is_peak = 1 if (8 <= hour <= 10) or (17 <= hour <= 19) else 0
        
        sequence.append([hour, minute, day_of_week, is_weekend, is_peak])

    # --- C. Scale and run Tensor ---
    # Convert to numpy, scale it, and shape it to [1, 24, 5]
    seq_array = np.array(sequence)
    seq_scaled = scaler_X.transform(seq_array).reshape(1, 24, 5)
    
    input_tensor = torch.FloatTensor(seq_scaled).to(device)

    # --- D. Inference ---
    with torch.no_grad():
        output = model(input_tensor)
        # Inverse transform the output
        pred_value = scaler_y.inverse_transform(output.cpu().numpy()).flatten()[0]

    # --- E. Apply Geographical Multiplier ---
    multiplier = ROUTE_MULTIPLIERS.get(query.base_traffic, 1.0)
    final_score = float(pred_value * multiplier)
    
    # Cap between 0 and 1
    final_score = max(0.0, min(1.0, final_score))

    status = "Severe Traffic" if final_score > 0.75 else "Moderate Traffic" if final_score > 0.4 else "Clear Flow"

    return {
        "route_id": query.route_id,
        "predicted_congestion": final_score,
        "status": status
    }