# Silent CKD Screener & Triage Pipeline

A two-tier Chronic Kidney Disease (CKD) screening and batch EMR triage system built to identify silent or undiagnosed kidney risk early using high-recall screening thresholds (**Watchlist**) alongside confirmatory clinical review thresholds (**High Priority**).

> **Clinical Note:** This application supports population/cohort screening and risk triage; it does not diagnose Chronic Kidney Disease on its own.

## Features

- **Batch EMR Triage (`silent_ckd_screener.py`):** Upload `.csv`, `.xlsx`, or `.xls` patient files, view cohort summary cards (**Total Patients**, **High Priority**, **Watchlist**, **Routine**), filter dynamically using multi-select tier controls (any single tier, combination of tiers, or all three), and export filtered or per-tier `.xlsx` files in memory (`io.BytesIO` + `openpyxl`).
- **Single Patient Quick Check:** Enter clinical and demographic inputs for an individual patient to inspect estimated CKD risk probability and assigned triage tier.
- **Adjustable Two-Tier Thresholds:** Tune **Watchlist Threshold** and **High Priority Threshold** sliders live in the sidebar.
- **Triage Scoring Engine (`ckd_triage_scorer.py`):** Loads the serialized screening bundle (`ckd_screening_bundle.joblib`), validates required features, computes predicted probabilities, assigns triage tiers, and generates summary statistics.
- **ETL & Exploration (`nhanes_ckd_etl.py`, `ckd_dashboard.py`):** Handles data preparation and exploratory/interactive visualization workflows.

## Project Structure

```text
.
├── silent_ckd_screener.py       # Streamlit web app (Batch EMR Triage & Single Patient Quick Check)
├── ckd_triage_scorer.py         # Model bundle loading, scoring, and two-tier triage logic
├── ckd_dashboard.py             # Streamlit dashboard view
├── nhanes_ckd_etl.py            # Data ingestion, cleaning, and ETL utilities
├── ckd_screening_bundle.joblib  # Serialized scikit-learn pipeline, feature metadata, and cutoffs
└── requirements.txt             # Python dependencies for local and Streamlit Cloud environments
```

## Local Setup & Running the App

1. **Clone the repository and navigate to the project directory:**

   ```bash
   git clone [https://github.com/Prosper-133/silent-ckd-screener.git](https://github.com/Prosper-133/silent-ckd-screener.git)
   cd silent_ckd_screener
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit screener:**

   ```bash
   streamlit run silent_ckd_screener.py
   ```

## Batch Triage Workflow

1. Open the **Batch EMR Triage** tab and upload a `.csv`, `.xlsx`, or `.xls` cohort file.
2. Adjust **Watchlist Threshold** and **High Priority Threshold** in the sidebar if your screening workflow requires custom cutoffs.
3. Check the KPI summary metrics for **Total Patients**, **High Priority**, **Watchlist**, and **Routine**.
4. Select one or more tiers in the multi-select filter to inspect matching records in the table.
5. Download Excel workbooks (`.xlsx`) for your current filtered selection or individually for **High Priority**, **Watchlist**, and **Routine**.

## Planned Next Steps

1. **One-Page Power BI Overview:** Create a focused single-page report summarizing total CKD respondents broken down by **aware vs. unaware** status, paired with key **CKD prevalence** visualizations.
2. **2021–2023 Cohort & Model Evaluation:** Collect and prepare the 2021–2023 dataset, run end-to-end model evaluation, and verify screening performance and thresholds across the updated cohort.
3. **Full README Documentation Update:** Expand and edit this `README.md` later on to document the full end-to-end project structure. This covers everything from data collection to model evaluation.
