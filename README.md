# 💳 AI Fraud Detection System

![CI](https://github.com/caglaeren/fraud-ai-system/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Modern%20API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)

## 🌍 Documentation

---
Choose your preferred language:

🇬🇧 English: [README.md](README.md)  
🇹🇷 Turkish: [tr.md](tr.md) 

---

## 🚀 New Features & Updates

### 🖥️ Interactive AI Dashboard
A professional-grade real-time monitoring interface built with **Streamlit**.
- **Live Transaction Feed:** Real-time monitoring of incoming transactions via WebSockets.
- **Dynamic Risk Scoring:** Instant visualization of fraud probability (0.0% - 100.0%) for each transaction.
- **Custom Dark Theme:** Modern UI designed for high-performance financial monitoring.
- **Decision Control:** Adjustable risk thresholds and display options (Auto-refresh, Alerts) directly from the sidebar.
- **Status Monitoring:** Real-time tracking of API connectivity and Model loading status.


### 🔌 RESTful API Integration
Powered by a high-performance **FastAPI** backend.
- **Scalable Architecture:** Separate API layer for seamless integration.
- **Real-time Inference:** Model predictions served via optimized endpoints.
- **Auto-Documentation:** Interactive API docs (Swagger) included.

### ⚡ Redis State Layer
**Redis** is used as a fast shared state layer between the API and the dashboard.
- **Live Transaction Stream:** Every prediction is pushed to a capped Redis list (last 100 records) that the Streamlit dashboard reads.
- **Aggregate Counters:** Total processed, total fraud and total amount are kept as Redis counters, so dashboard stats survive restarts.
- **Latency:** A single prediction takes ~50 ms server-side (mostly single-row Keras inference); Redis is not used as an inference cache.
- **Scalable Architecture:** Designed to handle high-concurrency traffic during peak financial activity.

---

### 📸 Dashboard Preview

The interface is divided into four specialized modules for comprehensive fraud management:

* 📊 **Dashboard** — Real-time system statistics, live transaction feed, and global risk metrics.
* 🎯 **Prediction** — Manual deep-dive tool for single transaction risk scoring and AI recommendations.
* 🧠 **Model Info** — Detailed breakdown of neural network architecture, training configurations, and performance metrics.
* ⚙️ **Settings** — Real-time decision control including risk threshold adjustments and export options.


#### 1️⃣ Real-time Monitoring & Live Feed
![Live Monitoring](assets/dashboard/live_monitor.png)
*Central hub displaying total transactions, blocked amounts, and a live stream with detailed risk levels (CRITICAL, MEDIUM, NONE).*

#### 2️⃣ Advanced Analytics & Risk Trends
![Advanced Analytics](assets/dashboard/analytics.png)
*Visual breakdown of risk score distributions and real-time risk trends over the last 50 transactions.*

#### 3️⃣ Single Transaction Analysis (Manual Predict)
![Single Transaction Analysis](assets/dashboard/manual_predict.png)
*Deep-dive tool for manual testing. Provides instant analysis results, confidence scores, and specific actionable recommendations (e.g., "Notify security team").*


---

A machine learning system designed to detect fraudulent credit card transactions using a neural network model trained on highly imbalanced financial data.

The project demonstrates a full machine learning pipeline including:
- Data exploration
- Data preprocessing
- Handling extreme class imbalance
- Neural network training
- Model evaluation
- Threshold optimization
- Fraud risk scoring


## 🚨 Problem

> Credit card fraud detection is a highly imbalanced classification problem where fraudulent transactions represent only a tiny fraction of all transactions.

The goal of this project is to build a machine learning system capable of:
- Detecting fraudulent transactions with high precision.
- Minimizing false positives to reduce user friction.
- Maximizing recall for fraud detection.



## 📊 Dataset

Dataset used:

**Credit Card Fraud Detection Dataset**

Source: [Kaggle - Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)


**Dataset characteristics:**
| Feature                 | Value                 |
| ----------------------- | --------------------- |
| Total transactions      | 284,807               |
| Fraudulent transactions | 492                   |
| Fraud ratio             | 0.173%                |
| Features                | 30 numerical features |

Most variables are anonymized using **PCA transformation**.

**Important fields:**
- `Time`
- `Amount`
- `V1 – V28 (PCA features)`
- `Class`

**Where:**
- `0` → Normal transaction
- `1` → Fraudulent transaction


### Dataset Access

The dataset is not included in this repository because it exceeds GitHub’s file size limit.

Download it from Kaggle and place it inside the `data/` folder:

`data/creditcard.csv`



## 📊 Exploratory Data Analysis (EDA) & Model Evaluation
The project includes several visualizations to understand the dataset.

### Class Distribution
![Class Distribution](assets/eda/class_distribution.png)


### Fraud vs Normal Transaction Amount
![Fraud vs Normal Transaction Amount](assets/eda/fraud_vs_normal_amount.png)


### Correlation Heatmap
![Correlation Heatmap](assets/eda/correlation_heatmap.png)


### ROC Curve
![ROC Curve](assets/model/roc_curve.png)


### Confusion Matrix
![Confusion Matrix](assets/model/confusion_matrix.png)



## 🧠 Model
The project implements a complete ML pipeline:

### 1️⃣ Data Loading

Handles dataset loading and class distribution inspection.

### 2️⃣ Preprocessing

Includes:

- Train/Test split
- Feature scaling
- Handling imbalanced data


### 3️⃣ Model Training

A classification model is trained to detect fraudulent transactions.

The system evaluates:

- Precision
- Recall
- F1 Score
- ROC-AUC

### 4️⃣ Threshold Optimization

Instead of using the default threshold (0.5), multiple thresholds are tested to find the best balance between:

| Threshold | Precision | Recall | F1       |
| --------- | --------- | ------ | -------- |
| 0.10      | 0.37      | 0.84   | 0.51     |
| 0.50      | 0.55      | 0.82   | 0.66     |
| 0.90      | 0.73      | 0.81   | **0.77** |


### Best Threshold:

`Threshold: 0.90`
`Best F1 Score: 0.7707`



## 📈 Results

Final model performance:
| Metric    | Score |
| --------- | ----- |
| Precision | 0.738 |
| Recall    | 0.806 |
| F1 Score  | 0.770 |
| ROC-AUC   | 0.958 |

**Interpretation**

- The model detects 80% of fraudulent transactions

- Maintains reasonable precision to reduce false alerts

- Demonstrates strong separation capability (ROC-AUC = 0.958)



## 📁 Project Structure

```
fraud-ai-system/
│
├── .github/workflows/
│   └── ci.yml               # GitHub Actions: runs the test suite on every push
│
├── src/                     # Core ML pipeline
│   ├── data_loader.py       # Data ingestion
│   ├── preprocessing.py     # Splitting, scaling, SMOTE / over / under-sampling
│   ├── visualization.py     # Plotting functions
│   ├── model.py             # ANN architecture
│   ├── trainer.py           # Training logic
│   └── evaluator.py         # Performance analysis & threshold tuning
│
├── utils/
│   └── metrics.py           # Precision / recall / F1 / ROC-AUC helpers
│
├── tests/                   # pytest suite (fake model + fake Redis, no server needed)
│   ├── conftest.py          # Shared fixtures
│   ├── test_api.py          # Endpoints, validation, rules, Redis, WebSocket
│   ├── test_helpers.py      # Risk level / status logic
│   ├── test_preprocessing.py
│   └── test_metrics.py
│
├── models/                  # Saved model artifacts
│   ├── fraud_model_<timestamp>.keras      # Latest model, loaded by the API
│   ├── model_metadata_<timestamp>.json    # Threshold, test metrics, config used
│   └── archive/             # Older training runs
│
├── data/                    # Put creditcard.csv here (ignored by Git)
├── assets/                  # Visual documentation
│   ├── eda/                 # Exploratory plots
│   ├── model/               # Confusion matrix, ROC curves
│   └── dashboard/           # UI screenshots
│
├── api.py                   # FastAPI backend (predict, batch, WebSocket alerts, Redis)
├── dashboard.py             # Streamlit dashboard
├── main.py                  # Full pipeline: EDA, training, evaluation, saving
├── config.yaml              # Hyperparameters and settings
├── pytest.ini
├── requirements.txt         # Runtime dependencies
├── requirements-dev.txt     # + pytest, httpx
├── README.md                # English documentation
└── tr.md                    # Turkish documentation
```


## ⚙️ Installation

1. **Clone the repository:**
```bash
git clone https://github.com/caglaeren/fraud-ai-system.git
cd fraud-ai-system
```

2. **Create and activate a virtual environment (recommended):**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Redis (needed for the live dashboard feed and counters):**
```bash
brew install redis && brew services start redis   # macOS
```
The API still answers predictions if Redis is down; it only skips the stream and counters.

## ▶️ Run the Project

1. **Run the full pipeline (train + evaluate + save model):**
```bash
python main.py
```
This needs `data/creditcard.csv` (see *Dataset Access* above). A trained model is already included in `models/`.

2. **Start the Backend API (FastAPI):**
```bash
uvicorn api:app --reload
```
API documentation: http://127.0.0.1:8000/docs

3. **Launch the AI Dashboard (Streamlit):**
```bash
streamlit run dashboard.py
```

## 🔌 API Endpoints (FastAPI)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health check |
| `/predict` | POST | Single transaction risk prediction |
| `/predict/batch` | POST | Batch prediction (max 500) |
| `/model/info` | GET | Model architecture & metadata |

**Sample Prediction Request:**
```json
POST /predict
{
  "transaction_id": "TXN-784512",
  "amount": 125.50,
  "currency": "USD",
  "time": 43200,
  "v_features": [0.1, -0.2, 0.3, ..., 0.05], // 28 PCA features
  "user_id": "USER-99",
  "merchant_id": "MERCH-404",
  "location": {
    "country": "Turkey",
    "city": "Ankara",
    "ip_address": "192.168.1.1"
  },
  "device": {
    "device_type": "Mobile",
    "os": "iOS",
    "is_emulator": false
  },
  "payment_method": "Credit Card"
}
```
**Response**
```json
{
 "transaction_id": "TXN-784512",
  "risk_score": 0.0395,
  "risk_level": "none",
  "is_fraud": false,
  "confidence": 1.0,
  "threshold": 0.5,
  "model_version": "v5.0.0",
  "timestamp": "2026-04-11T00:41:09.955Z",
  "status": "approved",
  "processing_time_ms": 54.54,
  "rules_triggered": [],
  "recommendations": ["Process normally"]
}
```

## 🔧 Configuration (`config.yaml`)

The system is fully customizable via a centralized `config.yaml` file. This allows you to tune hyperparameters and system behavior without touching the code:

```yaml
# Model Architecture
model:
  hidden_layers: [128, 64, 32, 16]
  dropout_rate: 0.3
  use_batch_norm: true
  activation: "relu"

# Training Strategy
training:
  epochs: 50
  batch_size: 2048
  learning_rate: 0.001
  early_stopping:
    enabled: true
    patience: 5
  learning_rate_scheduler:
    enabled: true
    factor: 0.5

# Advanced Sampling & Evaluation
sampling:
  method: "smote" # Options: oversample, undersample, smote

evaluation:
  default_threshold: 0.5
  threshold_range: [0.1, 0.9]

checkpoint:
  save_dir: "models/"
  monitor: "val_f1_score"
```

## 🧠 System Workflow
When you run the complete system:
1. **Data Ingestion & Analysis:** Automatically fetches the dataset and performs deep EDA.
2. **Smart Preprocessing:** Handles feature scaling and addresses imbalance using SMOTE.
3. **Neural Network Training:** Orchestrates a Deep ANN with Dropout and Batch Normalization.
4. **Real-time Decision Engine:** Categorizes transactions based on the `risk_score`:
5. **Deployment & Monitoring:** The **FastAPI** backend serves predictions (~50 ms each) and writes every result to **Redis** (a capped live stream plus counters). The **Streamlit Dashboard** reads them to visualize live traffic with security alerts.

| Risk Level | API Status | Action Taken |
| :--- | :--- | :--- |
| 🔴 **CRITICAL** | `blocked` | High-risk detected. Transaction is automatically **Rejected**. |
| 🟡 **MEDIUM** | `flagged` | Suspicious pattern. Sent for **Manual Review** & extra verification. |
| 🟢 **NONE** | `approved` | Low-risk verified. Transaction is processed **Seamlessly**. |


## 🧠 Key Takeaways

- Fraud detection is a highly imbalanced classification problem
- Accuracy alone is not meaningful
- Precision and recall must be balanced
- Threshold optimization significantly improves performance


## 🧪 Testing & CI

An automated `pytest` suite runs on every push through GitHub Actions.

- **API tests:** health check, prediction output, risk levels and statuses, rules engine, input validation, batch limit, threshold updates, WebSocket ping/pong.
- **Pipeline tests:** stratified split, scaler fitted on training data only, SMOTE / over / under-sampling.
- **Metric tests:** precision, recall, F1 and ROC-AUC checked against hand-computed values.
- **Mocks:** tests use a fake model and a fake Redis client, so no Redis server or training run is required.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## ⚠️ Known Limitations & Next Steps

- The test split is also used as validation data for early stopping and for choosing the threshold, so the reported metrics are slightly optimistic. Next step: a separate validation split, and a time-based split since the data is time-ordered.
- The `risk_score` returned by the API is the model output plus rule-based boosts (high amounts, unusual hours, emulator devices), so it is a hybrid score rather than a pure model probability.
- If the model cannot load or predict, the API falls back to a simulated score. A production system should return a 503 instead.
- The scaling constants for `Time` and `Amount` are hard-coded in `api.py`; the fitted scaler should be saved and loaded instead.
- Redis stores the live stream and counters; it is not an inference cache.
- Planned: gradient boosting comparison (XGBoost, LightGBM), drift monitoring, Docker.


## 👥 Authors & Contributors

| Name | Role | Profile |
| :--- | :--- | :--- |
| **Tuğba Çağla EREN** | Author | [@caglaeren](https://github.com/caglaeren) |
| **Zendi** | Contributor — support on the Streamlit dashboard and FastAPI layer | [@zenndi](https://github.com/zenndi) |

**License:** MIT (see [LICENSE](LICENSE))

---

## 📩 Contact & Support

If you have any questions, feel free to reach out:
- **LinkedIn:** [Tuğba Çağla EREN](https://www.linkedin.com/in/cagla-eren/)
- **Project Link:** [https://github.com/caglaeren/fraud-ai-system](https://github.com/caglaeren/fraud-ai-system)

---

> This project was developed as part of a comprehensive study on deep learning applications in financial security.