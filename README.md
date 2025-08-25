# Time-Series ML Forecasting

## Project Overview
This project explores **time-series machine learning forecasting** applied to a chemical batch process.  
The goal is to predict a **delayed target variable (moisture)** based on multiple real-time sensor signals collected during production.

The work highlights:
- Time-series preprocessing and delayed target alignment  
- Feature engineering (lagged features, rolling statistics, domain-inspired features)  
- ML modeling with XGBoost  
- Model evaluation and interpretation  

---

## Repository Structure
```
time-series-ml-forecasting/
│── material/
│ ├── images/
│ │ ├── delay.png
│ │ ├── high-level-schematic.png
│ │ └── moisture_values_per_batch.png
│ ├── batch_master.csv
│ ├── df_PI.csv
│── technical_assessment.ipynb
│── requirements.txt
│── README.md
```
---

## Data
Two input datasets are used:

- **`df_PI.csv`** – 1-second interval sensor data, including:  
  - Reactor performance (delayed target)  
  - Reaction flow, reactor pressure  
  - Inlet temperature & pressure, motor amps, filter pressure, byproduct  

- **`batch_master.csv`** – metadata with start and end indices for each batch.  

---

## Methodology

1. **Preprocessing**  
   - Align ~6s delay between reactor performance and target moisture.  
   - Trim batch edges to avoid leakage.  
   - Normalize time index within each batch.  

2. **Exploratory Data Analysis**  
   - Visualization of batch behavior.  
   - Correlation and autocorrelation checks.  
   - Stationarity testing.  

3. **Feature Engineering**  
   - Lag features for strongly correlated sensors.  
   - Rolling means and standard deviations.  
   - Domain-inspired features (e.g., pressure gradient, cumulative byproduct).  
   - Normalized time (`t_norm`, polynomial expansions).  

4. **Modeling**  
   - **Baseline:** XGBoost with raw sensor features.  
   - **Enhanced model:** XGBoost with engineered features.  
   - Chronological split: first 80% batches for training, last 20% for testing.  

5. **Evaluation**  
   - Metrics: RMSE, MAE, R², MAPE  
   - Batch-level error analysis  
   - Feature importance interpretation  

---

## Visualizations

### Reactor and Sensor Setup
A high-level schematic of the process and sensor placements.  

![Reactor Schematic](material/images/high-level-schematic.png)

---

### Moisture Values Across Batches
Moisture trajectories per batch show repeatable but slightly varying dynamics.  

![Moisture Values](material/images/moisture_values_per_batch.png)

---

### Target Delay Alignment
Illustrating the ~6s delay between measured reactor performance and actual moisture target.  

![Target Delay](material/images/delay.png)

---

## Results
- Enhanced model outperformed the baseline by leveraging engineered features.  
- **Key drivers of performance:** reactor pressure, normalized time (`t_norm`), and motor activity.  
- The model captures batch-level dynamics well, though anomalies remain in certain runs.  

---

## Learnings & Next Steps
- Target alignment is critical for realistic time-series forecasting.  
- Domain-inspired engineered features can greatly improve predictive power.  
- Future extensions:  
  - Deep learning models (LSTM, TCN)  
  - Hybrid physical + ML models  
  - Anomaly detection for underperforming batches  

---

## Tech Stack
- **Python**  
- pandas, numpy, scikit-learn  
- xgboost, lightgbm, statsmodels  
- matplotlib, seaborn, plotly  

---

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/time-series-ml-forecasting.git
   cd time-series-ml-forecasting
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
3. Run the notebook

---
