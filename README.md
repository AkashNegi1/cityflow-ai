# 🚦 CityFlow AI

> **A Spatio-Temporal deep learning engine that forecasts urban traffic bottlenecks without relying on expensive live APIs.**

CityFlow AI is a proactive urban traffic forecasting prototype. Instead of polling reactive, costly live-traffic APIs, it uses a custom neural network to predict future traffic volumes based on pure temporal rhythms, mapping those predictions to physical city bottlenecks in real-time.

---

## 🏗️ Core Architecture

CityFlow AI is built on a decoupled Spatio-Temporal architecture, split into three main layers:

### 1. 🧠 The Brain (ML / Time)

A PyTorch-based Hybrid Neural Network:

* Uses **LSTM (Long Short-Term Memory)** to capture long-term patterns (daily/weekly trends)
* Uses **GRU (Gated Recurrent Unit)** to capture short-term fluctuations

### 2. ⚡ The Nervous System (Backend / Space)

A FastAPI service that maps temporal predictions to spatial congestion:

```math
P_{final} = M(t) \times W_{spatial}
```

Where:

* `M(t)` → Model prediction (temporal)
* `W_spatial` → Capacity-based spatial weight

### 3. 🎨 The Face (Frontend / UI)

A responsive React dashboard:

* Uses **CartoDB Dark Matter** tiles
* Visualizes congestion via **GeoJSON**
* Acts as a real-time traffic command center

```mermaid
graph TD
    %% Define Styles
    classDef frontend fill:#1E293B,stroke:#3B82F6,stroke-width:2px,color:#fff;
    classDef backend fill:#1E293B,stroke:#10B981,stroke-width:2px,color:#fff;
    classDef ml fill:#1E293B,stroke:#EF4444,stroke-width:2px,color:#fff;
    classDef user node,fill:#F59E0B,stroke:#B45309,stroke-width:2px,color:#fff;

    User((👤 User)):::user

    subgraph The Face [🖥️ Frontend: React + Leaflet]
        UI[User Interface Parameters]:::frontend
        Map[CartoDB Spatial Map]:::frontend
    end

    subgraph The Nervous System [⚙️ Backend: FastAPI]
        API[REST API Endpoint]:::backend
        Heuristic["Spatial Heuristic Layer <br/> P_final = M_t * W_spatial"]:::backend
    end

    subgraph The Brain [🧠 ML: PyTorch]
        Features["Cyclical Time Encoding <br/> sin/cos"]:::ml
        Model[LSTM-GRU Hybrid Model]:::ml
    end

    %% Data Flow
    User -->|"Selects Time & Route"| UI
    UI -->|"JSON Request"| API
    
    API -->|"Time Features"| Features
    Features -->|"Tensors"| Model
    Model -->|"Temporal Prediction M_t"| Heuristic
    Heuristic -->|"Applies Route Capacity"| API
    
    API -->|"Congestion Score & State"| Map
    Map -->|"Visualizes Red/Yellow/Green"| User
```
---

## 🚀 Getting Started (Run Locally)

Follow these steps to run the full system locally.

### 📦 Prerequisites

* Python 3.9+
* Node.js & npm

---

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/cityflow-ai.git
cd cityflow-ai
```

---

### 2. Start the Backend (FastAPI + PyTorch)

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate environment
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn api:app --reload
```

Backend will run on:
👉 http://localhost:8000

---

### 3. Start the Frontend (React + Vite)

Open a new terminal:

```bash
cd frontend

npm install
npm run dev
```

Frontend will run on:
👉 http://localhost:5173

---

## 🧠 Machine Learning Details

### 🔁 Feature Engineering

To represent time as cyclical (e.g., 23:00 ≈ 00:00), we used:

* **Cyclical Encoding**

  * `sin(time)`
  * `cos(time)`

---

### 📊 Training & Validation

* Trained on **synthetic urban traffic data**
* Focused on routes in Chandigarh:

  * Madhya Marg
  * Vidya Path

Project includes:

* Training scripts
* Sample datasets
* Validation metrics (`metrics.json`)

📁 Located in:

```
ml_training/
```

---

## 💻 Tech Stack

### 🧠 Machine Learning

* PyTorch
* Scikit-learn
* Pandas
* NumPy

### ⚙️ Backend

* Python
* FastAPI
* Uvicorn

### 🎨 Frontend

* React
* Tailwind CSS
* Vite

### 🗺️ Spatial / Mapping

* React-Leaflet
* OpenStreetMap
* CartoDB (Dark Matter)
* GeoJSON

---

## 🔮 Future Scope (V2 Roadmap)

This prototype validates the core mathematical idea. Next steps:

### 🧩 Graph Neural Networks (T-GCN)

* Move from LSTM-GRU → **Temporal Graph Networks**
* Capture **traffic ripple effects** across connected roads

### 🌦️ External Context Vectors

* Integrate:

  * Weather APIs
  * Local events
* Improve anomaly prediction

### 🔄 Continuous MLOps

* Daily ingestion of real traffic data
* Weekly automated retraining pipeline

---

## ⭐ Key Idea

> Predict traffic **before it happens**, not just react to it.

CityFlow AI shifts traffic systems from **reactive → predictive intelligence**.
