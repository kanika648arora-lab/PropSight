# PropSight — House Price Prediction System

An end-to-end Machine Learning web application built with **Scikit-learn (Linear Regression)** and **Streamlit** to analyze historical residential property listings in Bengaluru and predict house valuations in Indian Rupees (INR Lakhs / Crores).

---

## Project Overview & Objectives

PropSight is designed as a modular, production-structured academic internship project demonstrating how to build, validate, evaluate, and serve a genuine regression pipeline without synthetic data, target leakage, or hardcoded predictions.

**Core Objectives:**
1. Acquire and validate a genuine, publicly available housing dataset with provenance tracking.
2. Build a reproducible, leak-free data cleaning and Scikit-learn preprocessing pipeline (`ColumnTransformer` + `Pipeline`).
3. Train and evaluate a genuine **Linear Regression** model (`sklearn.linear_model.LinearRegression`) on an 80/20 train-test split.
4. Persist the fitted pipeline, metrics, and metadata as versioned artifacts using safe atomic replacement.
5. Deliver a clean, responsive, multi-page **Streamlit** real-estate analytics application with interactive inference, side-by-side comparison, EDA, and safe model retraining.
6. Provide a **Google Colab-compatible Jupyter notebook** that reuses the exact same `src/` modules.

---

## Features

- **Page 1 — Executive Dashboard**: Live dataset KPIs (total properties, average/minimum/maximum price, average area), dataset & model status badges, and 4 analytical charts (price distribution, area distribution, area vs price regression trendline, top location averages).
- **Page 2 — House Price Predictor**: Interactive property input form with input validation, Indian Rupee (`₹ Lakhs` / `₹ Crores` / `₹ XX,XX,XXX`) currency formatting, implied `₹/sq ft`, reset controls, side-by-side two-property comparison, session prediction history, and CSV export.
- **Page 3 — Dataset Explorer**: Schema & dtype inspection, missing-value and duplicate summaries, numerical statistics, feature distribution charts, Pearson correlation heatmap, and validated custom CSV upload (invalid CSVs are rejected without altering the active dataset or model).
- **Page 4 — Model Performance**: Real test-set evaluation metrics (`R² Score`, `MAE`, `MSE`, `RMSE`), Actual vs Predicted scatter plot, Residual plot, Residual distribution, and Linear Regression coefficient analysis with JSON/CSV downloads.
- **Page 5 — Model Training & Management**: Live retraining on raw or validated custom datasets with progress indicators and **safe atomic model replacement** (existing model artifacts are preserved if validation or training fails).

---

## Technology Stack

- **Language:** Python 3.10+
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit
- **Notebook Compatibility:** Jupyter / Google Colab (`nbformat`)

---

## Dataset Source & Licence

- **Dataset:** Bengaluru House Price Dataset (`Bengaluru_House_Data.csv`)
- **Primary Source:** [Kaggle — Bengaluru House price data (amitabhajoy)](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)
- **Alternative Public Mirror:** `https://raw.githubusercontent.com/dphi-official/Datasets/master/Bengaluru_House_Data.csv`
- **Licence:** CC0: Public Domain
- **Raw Volume:** 13,320 records, 9 original columns (`area_type`, `availability`, `location`, `size`, `society`, `total_sqft`, `bath`, `balcony`, `price`)
- **Target Variable:** `price` (in INR Lakhs)
- **Provenance Metadata:** Automatically recorded in [`dataset/raw/dataset_metadata.json`](dataset/raw/dataset_metadata.json)

---

## Data Preprocessing & Leakage Prevention

Implemented in [`src/preprocessing.py`](src/preprocessing.py):
1. **Raw Preservation:** Original CSV in `dataset/raw/` is never overwritten; cleaned output is saved separately to `dataset/processed/cleaned_bengaluru_housing.csv`.
2. **Text & Schema Normalization:** Strips and collapses repeated whitespace in `area_type` and `location`; groups `availability` into `Ready To Move` vs `Under Construction / Scheduled`.
3. **Unit & Range Parsing:** Converts hyphenated `total_sqft` ranges (e.g., `2100 - 2850`) into midpoints and converts standard unit strings (`Sq. Meter`, `Sq. Yards`, `Acres`, `Cents`, `Guntha`, `Grounds`, `Perch`) to square feet.
4. **BHK Extraction:** Parses numeric bedroom counts (`bhk`) from `size` strings (`2 BHK`, `4 Bedroom`, `1 RK`).
5. **Missing Values & Deduplication:** Drops records missing essential structural fields (`location`, `bhk`, `total_sqft`, `bath`, `price`), drops 530 duplicate entries, and uses a training-fitted `SimpleImputer(strategy="median")` inside the pipeline for optional numeric fields (`balcony`).
6. **Outlier Filtering:** Removes physically unrealistic records (`total_sqft` outside `300–10,000`, `total_sqft / bhk < 300`, `bath > bhk + 2`, `bhk > 8`, `price` outside `₹10L–₹500L`, and implied rate outside `₹1,800–₹15,000 / sq ft`).
7. **Zero Target Leakage:** Target-derived `price_per_sqft` is **never** included as a model input feature. All scaling (`StandardScaler`) and categorical encodings (`OneHotEncoder` with `min_frequency=10` and `handle_unknown="infrequent_if_exist"` for `location`, plus `drop="first"` for `area_type` and `availability_status`) are fitted strictly on the 80% training split inside a Scikit-learn `ColumnTransformer`.

---

## Linear Regression Methodology & Evaluation

Implemented in [`src/train_model.py`](src/train_model.py) and [`src/evaluation.py`](src/evaluation.py):
- **Split:** 80% Training (`9,112` records) / 20% Unseen Testing (`2,279` records) with `random_state=42` from `11,391` cleaned records.
- **Estimator:** `sklearn.linear_model.LinearRegression()`
- **Features Used (7):** `location`, `area_type`, `availability_status`, `total_sqft`, `bhk`, `bath`, `balcony` (expanding to 196 encoded columns after `OneHotEncoder`).
- **Observed Test-Set Performance:**
  - **R² Score:** `0.7602`
  - **Mean Absolute Error (MAE):** `₹ 21.96 Lakhs`
  - **Mean Squared Error (MSE):** `1,254.12 L²`
  - **Root Mean Squared Error (RMSE):** `₹ 35.41 Lakhs`

Saved artifacts in `models/`:
- `models/house_price_model.pkl` — Fitted Scikit-learn `Pipeline` (`ColumnTransformer` + `LinearRegression`)
- `models/model_metrics.json` — Unseen test-set evaluation metrics
- `models/model_metadata.json` — Training counts, feature definitions, location vocabulary, and bounds
- `models/test_evaluation_data.csv` — Unseen test predictions & residuals for diagnostic plots
- `models/feature_coefficients.csv` — Ranked model coefficients

---

## Project Structure

```text
PropSight/
├── .streamlit/
│   └── config.toml
├── app.py
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Predict_House_Price.py
│   ├── 3_Dataset_Explorer.py
│   ├── 4_Model_Performance.py
│   └── 5_Model_Management.py
├── dataset/
│   ├── raw/
│   │   ├── Bengaluru_House_Data.csv
│   │   └── dataset_metadata.json
│   └── processed/
│       └── cleaned_bengaluru_housing.csv
├── models/
│   ├── house_price_model.pkl
│   ├── model_metrics.json
│   ├── model_metadata.json
│   ├── test_evaluation_data.csv
│   └── feature_coefficients.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── predict.py
│   ├── evaluation.py
│   └── ui.py
├── assets/
│   ├── hero_banner.jpg
│   ├── house_preview.jpg
│   └── sidebar_logo.png
├── notebooks/
│   └── model_training.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation & Running Locally

### 1. Create a Virtual Environment & Install Dependencies
```bash
git clone <your-repo-url>
cd PropSight
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install packages:
```bash
pip install -r requirements.txt
```

### 2. Acquire Dataset & Train the Model (CLI)
```bash
python -m src.data_loader
python -m src.train_model
```

### 3. Launch the Streamlit Application
```bash
streamlit run app.py
```

### 4. Retraining via UI or Google Colab
- **Streamlit UI:** Open **Model Training** in the sidebar, pick a validated CSV dataset, configure split/random state, and click **Retrain Model**.
- **Google Colab:** Open `notebooks/model_training.ipynb` in Google Colab (with the repository cloned/uploaded) and run all cells; the notebook imports directly from `src/` so training logic remains identical.

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`.gitignore` excludes `.venv/`, `__pycache__/`, `dataset/custom/`, and secrets while keeping `dataset/raw/`, `models/`, `src/`, `pages/`, and `app.py`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repository.
3. Set **Main file path** to `app.py` and click **Deploy**.

---

## Limitations of Historical Housing Data

- The dataset reflects **historical Bengaluru residential listings** (priced in INR Lakhs), not real-time market quotes, builder price revisions, or recent metro/infrastructure appreciation.
- Ordinary Least Squares (`LinearRegression`) captures additive linear contributions across area, BHK/bathrooms, area type, and locality intercepts; non-linear hyper-local effects (floor level, facing, building age, furnishing, or micro-street amenities) are absent from the source dataset.
- Predictions should be treated as data-driven analytical estimates rather than formal financial or legal property appraisals.
