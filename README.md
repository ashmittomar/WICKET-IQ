
# 🏏 WICKET-IQ
### AI-Powered Cricket Analytics & Strategy Intelligence

**Decode the Game. Predict the Possibilities.**

WICKET-IQ is a machine-learning-powered cricket analytics platform designed to analyze historical cricket data and predict match outcomes using statistical features and XGBoost.

The platform processes ball-by-ball cricket data and transforms it into useful insights for match prediction, team performance analysis and player performance research.

---

## 🚀 Project Overview

WICKET-IQ aims to bring data science and cricket together through an intelligent prediction platform.

The project currently supports IPL match-winner prediction and is being developed towards multi-competition prediction.

### Key Objectives

- Process large-scale ball-by-ball cricket datasets.
- Perform cricket data cleaning and feature engineering.
- Analyze historical team, batter and bowler performance.
- Develop machine-learning models for cricket predictions.
- Estimate match-winning probabilities.
- Build an interactive web application using Flask.

---

## ✨ Features

### 1. Match Winner Prediction
- IPL match prediction using XGBoost.
- Team selection and match configuration.
- Season, venue and city selection.
- Toss winner and toss decision inputs.
- Estimated win probabilities for both teams.
- Historical team-form information.
- Head-to-head match information.

### 2. Innings Score Prediction
- Predict final innings scores using match-state information.
- Supports prediction snapshots at 6, 10 and 15 overs.
- Uses current score, wickets, run rate and other match features.

### 3. Player Performance Prediction
- Batter runs prediction.
- Bowler wicket prediction.
- Historical player-performance features.

### 4. Cricket Data Engineering
- JSON and CSV data processing.
- Unified delivery-level dataset.
- Match metadata extraction.
- Data validation and quality checks.
- Advanced innings statistics.
- Batter, bowler and team feature engineering.

---

## 🏆 Supported Competitions

The project has processed datasets from four cricket competitions.

| Competition | Matches Processed | Prediction Status |
|---|---:|---|
| IPL | 1,243 | Available |
| T20I | 5,951 | Under development |
| BBL | 668 | Under development |
| WPL | 88 | Under development |
| **Total** | **7,950** | |

**Note:** The currently integrated match-winner prediction model is trained specifically on IPL data. Other competitions are not yet supported by the match prediction interface.

---

## 📊 Dataset Overview

The project uses historical cricket data from Cricsheet.

### Processed Dataset Statistics

| Metric | Value |
|---|---:|
| Total Matches | 7,950 |
| Total Deliveries | 1,814,961 |
| Total Recorded Runs | 2,103,208 |
| Source Wicket Count | 98,925 |

### Dataset Processing

The data engineering pipeline includes:

1. Raw data extraction.
2. JSON and CSV parsing.
3. Data standardization.
4. Match metadata processing.
5. Delivery sequence validation.
6. Duplicate detection.
7. Data quality auditing.
8. Advanced statistical feature engineering.

**Dataset files are not included in this GitHub repository due to their size.**

---

## 🤖 Machine Learning Models

The project explores multiple machine-learning approaches.

| Model | Algorithm | Task |
|---|---|---|
| Match Winner | XGBoost | IPL match outcome prediction |
| Innings Score | XGBoost | Final innings score prediction |
| Batter Performance | XGBoost | Batter runs prediction |
| Bowler Performance | XGBoost | Bowler wickets prediction |

### IPL Match Winner Model

The best current match-winner model uses XGBoost.

**Chronological Evaluation:**

| Metric | Result |
|---|---:|
| Accuracy | 53.85% |
| Macro F1 | 0.5362 |
| ROC-AUC | 0.5288 |

The model uses historical team-form information, match details and toss-related features.

Its performance is modest, so its predicted probabilities should be treated as estimates rather than guaranteed outcomes.

### Innings Score Model

| Metric | Result |
|---|---:|
| MAE | 21.11 |
| RMSE | 27.36 |
| R² | 0.3878 |

The model achieved approximately 11.9% lower MAE than the current run-rate projection baseline on the chronological test set.

### Batter Prediction Model

| Metric | Result |
|---|---:|
| MAE | 16.37 |
| RMSE | 22.37 |
| R² | 0.0778 |

### Bowler Prediction Model

| Metric | Result |
|---|---:|
| MAE | 0.7892 wickets |
| RMSE | 1.0103 wickets |
| R² | 0.0105 |

Player prediction models have limited predictive signal and are experimental.

---

## 🛠️ Technology Stack

### Programming Languages
- Python
- JavaScript
- HTML
- CSS
- SQL

### Data Science & Machine Learning
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn

### Backend
- Flask
- Flask-CORS
- Python

### Frontend
- HTML5
- CSS3
- JavaScript

### Data Storage
- Parquet
- JSON
- CSV

### Development Tools
- Git
- GitHub
- VS Code
- Jupyter Notebook
- Ubuntu / WSL

---

## 📁 Project Structure

```text
WICKET-IQ/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── public/
│   └── src/
│
├── src/
│   ├── data/
│   │   ├── process_json.py
│   │   ├── process_csv.py
│   │   ├── process_all_matches.py
│   │   ├── standardize_data.py
│   │   └── ...
│   │
│   └── models/
│       ├── train_match_winner.py
│       ├── train_xgboost_model.py
│       ├── train_innings_score_model.py
│       ├── train_batter_prediction_model.py
│       ├── train_bowler_prediction_model.py
│       └── ...
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│   └── index.html
│
├── dataset/       # Local only - not tracked by Git
├── models/        # Local only - not tracked by Git
└── reports/       # Local only - not tracked by Git
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.12
- Git
- Ubuntu / WSL or a compatible Python environment

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/WICKET-IQ.git

cd WICKET-IQ
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Prepare Local Data and Model Files

The datasets and trained model artifacts are intentionally excluded from GitHub.

To run the prediction application, you must obtain or generate the required local datasets and model artifacts using the project processing and training scripts.

The Flask application expects its required model and processed feature files to be available in their configured local paths.

### 5. Start the Flask Application

```bash
python app.py
```

Open the application:

```text
http://127.0.0.1:5000
```

---

## 🔌 API Endpoints

The Flask application currently exposes endpoints including:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Main website |
| `/api/health` | GET | Application health |
| `/api/models` | GET | Model information |
| `/api/competitions` | GET | Competition information |
| `/api/players` | GET | Player information |
| `/api/teams` | GET | Team information |
| `/api/matches` | GET | Match information |
| `/api/prediction/options` | GET | Prediction dropdown options |
| `/api/predict/match` | POST | Generate match prediction |

---

## 🔮 Future Development

Planned improvements include:

- T20I match-winner prediction.
- BBL match-winner prediction.
- WPL match-winner prediction.
- Multi-competition prediction interface.
- Improved chronological model evaluation.
- More advanced team-form features.
- Player availability and Playing XI integration.
- Improved prediction explainability.
- Better model calibration and probability reliability.

---

## ⚠️ Disclaimer

WICKET-IQ is an experimental cricket analytics and machine-learning project.

Predictions are based on historical data and trained machine-learning models. They are not guaranteed outcomes and should not be treated as betting advice.

---

## 👨‍💻 Developed By

**Ashmit Tomar**

Designed & Developed by Ashmit Tomar.

Project: WICKET-IQ — AI-Powered Cricket Analytics & Strategy Intelligence.

---

**Decode the Game. Predict the Possibilities.** 🏏
