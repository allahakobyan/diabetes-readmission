# Predicting 30-Day Hospital Readmission of Diabetic Patients
# [▶ OPEN THE WEBSITE](https://diabetes-readmission-5b4zytp76uhdknqimhecvb.streamlit.app)

Final Machine Learning Project — French University in Armenia (UFAR) · Université de Toulouse

An end-to-end machine-learning workflow that estimates, at discharge, the risk that a diabetic patient will be
readmitted to hospital within 30 days — from data collection (API, official code dictionary, dynamic web scraping)
through cleaning, exploratory analysis, modelling, evaluation and interpretation, to an interactive web application.

## Project structure

```
diabetes_readmission/
├── notebooks/
│   ├── 01_data_preparation.ipynb     Setup and data collection (UCI API)
│   ├── 02_data_understanding.ipynb   Data understanding + data-quality audit (+ official code dictionary)
│   ├── 03_web_scraping.ipynb         Dynamic web scraping of drug classes (Selenium, NLM RxClass)
│   ├── 04_data_cleaning.ipynb        Cleaning, transformation, feature engineering
│   ├── 05_eda.ipynb                  Exploratory data analysis + findings
│   └── 06_modeling.ipynb             Modelling, tuning, evaluation, comparison, interpretation
├── data/
│   ├── raw/                          Original data (never modified)
│   ├── external/                     Scraped drug classes
│   └── processed/                    Cleaned dataset
├── figures/                          All charts used in the report and the website
├── models/                           Final model (best_model.joblib) + metadata + comparison table
├── app.py                            Project website (Streamlit)
├── run_app.bat                       Double-click to start the website (Windows)
└── requirements.txt                  Exact library versions
```

## How to reproduce

1. Install Python 3.13 and create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt        (Windows)
   .venv/bin/python -m pip install -r requirements.txt            (Mac/Linux)
   ```
2. Run the notebooks **in order** (01 → 06) with the `.venv` kernel ("Run All" in each).
   - Internet is needed only on the first run (UCI download, code dictionary, web scraping). Results are cached
     in `data/`, so later runs work offline.
   - Notebook 03 needs Google Chrome (Selenium drives it in the background).
   - Notebook 06 takes about 5–10 minutes (hyperparameter search).
3. Start the website: double-click `run_app.bat`, or run
   ```
   .venv\Scripts\python -m streamlit run app.py
   ```

All random operations use `random_state=42`, so results are reproducible.

## Data sources

| Source | Content | Access method |
|---|---|---|
| UCI ML Repository — *Diabetes 130-US Hospitals 1999–2008* (Strack et al., 2014) | 101,766 hospital encounters, 50 variables | `ucimlrepo` API |
| UCI — `IDs_mapping.csv` | Meaning of admission / discharge / source codes | download of the official archive |
| U.S. National Library of Medicine — RxClass | Pharmacological class of each diabetes drug | dynamic web scraping with Selenium |

## Method in brief

- **Cleaning:** removal of death/hospice encounters (cannot be readmitted), explicit categories for missing values,
  hidden missing codes merged, ICD-9 codes grouped into 9 disease groups, scraped drug classes → 5 features.
- **Target:** `readmitted_30` = readmitted within 30 days (11.4% positives).
- **Validation:** 80/20 train/test split **grouped by patient**; 3-fold grouped cross-validation on the
  training set for tuning; one-hot encoding and scaling fitted on the training set only (no leakage).
- **Models:** Logistic Regression, k-NN, Decision Tree, Random Forest.
- **Interpretation:** Random Forest feature importance, logistic-regression coefficients, risk groups.

## Main results

Random Forest is the best model: test ROC-AUC 0.674 (Logistic Regression 0.662, Decision Tree 0.654, KNN 0.629).
See `notebooks/06_modeling.ipynb` and `models/model_comparison.csv`.

*Educational project — the model is not a medical device.*
