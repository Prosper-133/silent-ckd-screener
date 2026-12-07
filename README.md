# 🩺 Silent Chronic Kidney Disease (CKD) Clinical Explorer

<img width="1920" height="1080" alt="ckd_slide_ckd_stage_2" src="https://github.com/user-attachments/assets/eef7fdb3-6992-476c-a54d-b32163e24852" />


Early-stage Chronic Kidney Disease (CKD) is often silent. Many people living with reduced kidney function or albuminuria feel fine and do not know their kidneys are affected until a routine checkup or lab test flags an issue. Because primary care and hospital visits already collect key vitals, lab markers, and clinical risk factors, screening patient records early helps clinicians spot high-risk cases sooner and order confirmatory tests like eGFR and urine albumin-to-creatinine ratio (uACR).

This project combines a data preparation and machine learning workflow with an interactive Streamlit dashboard (`ckd_dashboard.py`) built around NHANES adult data to explore CKD stages, clinical risk factors, silent/undiagnosed CKD profiles, and healthy baseline patterns.

---

## 📌 Cohort & Screening Insights

Across the data preparation, feature engineering, and modeling pipeline:

* **Data Cleaning & Cohort Size:** Started with 5,265 merged NHANES records across 32 columns, removed 88 rows containing legacy SAS numeric underflow artifacts (`5.397605e-79` in `poverty_income_ratio` and diastolic blood pressure readings), verified zero physiological contradictions, and arrived at 5,177 clean records and 4,752 feature-engineered adult records with verified kidney biomarkers.
* **CKD Prevalence & Class Imbalance:** Identified 902 CKD cases out of 4,752 respondents (19.0% prevalence, roughly a 4.27:1 healthy-to-CKD ratio), making recall-focused screening and class weighting important so silent cases are not missed.
* **KDIGO Staging Breakdown:** Classified filtration stages (`G1` through `G5` via 2021 CKD-EPI eGFR) and albuminuria stages (`A1` normal: 4,098; `A2` microalbuminuria: 539; `A3` macroalbuminuria: 115) into four KDIGO risk tiers (`Low Risk`: 3,850; `Moderately Increased Risk`: 628; `High Risk`: 172; `Very High Risk`: 102).
* **Key Clinical & Risk Signals:** Showed that age, glycemic status / HbA1c, systolic blood pressure, and serum uric acid are strong correlates and tree-based predictors of CKD risk prior to ordering formal kidney staging labs.
* **Missingness Profile:** Confirmed that while some fields have moderate missingness (such as `poverty_income_ratio` at 13.33% and initial blood pressure readings around 11.49%), pipeline-level median/mode imputation and averaged blood pressure readings (`clean_systolic_bp`, `clean_diastolic_bp`) preserve usable clinical records without dropping entire features.

---

## 🛠️ Data Preparation & Feature Engineering

In `ckd_dashboard.py`, the application loads `nhanes_2017_2018_ckd_dashboard.xlsx` (cached with `@st.cache_data`) and derives clinical groupings and stage labels used across the dashboard:

* **CKD Stage Grouping (`ckd_stage_group` & `ckd_stage_label`):** Maps `kdigo_g_stage` (`G1`–`G5`)—or falls back to `egfr_2021` cutoffs—into `CKD Stage 1` through `CKD Stage 5`, labeling non-CKD respondents as `Normal (No Damage)`.
* **Vital & Lab Categories:** Creates `bp_category` (`Elevated BP (≥130/80)` vs. `Normal BP (<130/80)`), `hba1c_category` (`Normal (<5.7%)`, `Prediabetes (5.7–6.4%)`, `Diabetes (≥6.5%)`), and sex-specific `uric_acid_category` (`> 7.0 mg/dL` for males, `> 6.0 mg/dL` for females).
* **Demographic & Awareness Groups:** Groups `age_years` into `18–39 yrs`, `40–59 yrs`, and `60+ yrs`, and categorizes respondents into `No CKD (Healthy Controls)`, `Undiagnosed CKD (Silent)`, and `Diagnosed CKD (Aware)` when `told_failing_kidneys` is present.

---

## 🔍 Exploratory Data Analysis & Correlation Heatmap

Exploratory data analysis examines how CKD prevalence and stage distributions vary across demographics, healthcare utilization, binary clinical risk factors (`taking_bp_meds`, `diagnosed_hypertension`, `has_cvd_history`, `told_had_diabetes`, `had_kidney_stones`), and continuous markers (`age_years`, `clean_systolic_bp`, `glycohemoglobin_hba1c_pct`, `serum_uric_acid_mg_dl`).

### 🔥 Correlation Heatmap

A correlation heatmap across numeric clinical variables, vital signs, lab markers, and kidney risk indicators helps summarize linear and rank relationships in one view:

* Captures how blood pressure, glycemic load (HbA1c), serum uric acid, and age relate to one another and to kidney function/stage indicators.
* Highlights why undiagnosed individuals often already present with elevated blood pressure, HbA1c, or uric acid during routine visits even before kidney disease is formally recognized.
* Pairs naturally with group comparisons so continuous correlations are interpreted alongside clinical thresholds and stage breakdowns.

---

## 🖥️ Interactive Dashboard 

### Clinical Explorer Views (`ckd_dashboard.py`)

<img width="1920" height="1080" alt="ckd_slide_ckd_stage_2" src="https://github.com/user-attachments/assets/c8b4ed43-94c7-4e44-b80f-8ddc4b9441d9" />
<img width="1920" height="1080" alt="ckd_slide_ckd_stage_1" src="https://github.com/user-attachments/assets/919f73fb-0a7a-4882-9b53-851faad1431a" />

* **Stage & Baseline Selector:** Switch between `Normal (No Damage)`, `All CKD Stages`, and `CKD Stage 1` through `CKD Stage 5`.
* **Dynamic KPI Cards:** Shows healthy respondent counts and normal baseline shares (`BP`, `HbA1c`, `Uric Acid`) in the healthy view, or stage/CKD respondent counts and `% Undiagnosed` (`told_failing_kidneys == "No"`) in CKD views.
* **Three-Column Layout:** Displays left/right interactive Plotly bar charts for *Demographics & Lifestyle*, *Healthcare Utilization*, *Clinical Risk Factors* (`Yes` vs. `No`), and *Vital & Lab Results*, paired with a center anatomical kidney image (`ckd_img/`), pathology note, and a one-click `.png` slide export (`build_prevalence_sheet_png`).
* **Silent Risk Profile Section:** Compares `Undiagnosed CKD (Silent)`, `Diagnosed CKD (Aware)`, and `No CKD (Healthy Controls)` using a marker selector boxplot (`age_years`, `clean_systolic_bp`, `glycohemoglobin_hba1c_pct`, `serum_uric_acid_mg_dl`) alongside a donut chart and summary table of CKD awareness shares.

### Triage & Risk Thresholding

* Supports single-patient and batch EMR screening workflows (such as batch uploads of up to 200 patient rows) to flag high-risk individuals for confirmatory eGFR and uACR testing.
* Allows adjusting the probability threshold to balance sensitivity and follow-up workload—for example, `gb_ckd_weighted` achieves `0.9834` recall at threshold `0.123` (with `0.2011` precision), catching nearly all CKD cases at a lower cutoff while higher cutoffs reduce false-positive referrals.

---

## 📁 Project Structure

```text
.
├── ckd_dashboard.py                    # Interactive Streamlit clinical explorer & PNG slide exporter
├── nhanes_2017_2018_ckd_dashboard.xlsx # Processed NHANES dataset used by the dashboard
├── ckd_img/                            # Stage-specific kidney anatomy images (Normal, Stages 1-5)
├── README.md                           # Project documentation
└── ...                                 # Data prep, feature engineering, modeling notebooks & scripts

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
