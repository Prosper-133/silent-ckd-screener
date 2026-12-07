🩺 Silent Chronic Kidney Disease (CKD) Clinical Explorer

<img width="1920" height="1080" alt="ckd_slide_ckd_stage_2" src="https://github.com/user-attachments/assets/c3cdeb1d-39e6-4f4c-bee5-94413e26d1ef" />


Early-stage Chronic Kidney Disease (CKD) is often silent. Most people with early kidney damage feel completely normal and don't realize their kidneys are affected until routine checkups or lab tests uncover it. Because everyday primary care and hospital visits already capture key vitals, lab markers, and risk factors, spotting silent CKD early gives clinicians a practical window to order confirmatory eGFR and uACR tests and protect kidney function.

---

## 📥 Data Collection

- **ETL Speed & Automation:** Built and ran an ETL pipeline that extracted, transformed, and loaded the data in **19 seconds**, eliminating manual bottlenecks and saving time for downstream power analysis and modeling.

---

## 🧹 Data Cleaning

- **Cohort Size & Sanitization:** Started with **5,265** merged NHANES records across **32** columns, removed **88** rows affected by legacy SAS numeric underflow artifacts (`5.397605e-79` in `poverty_income_ratio` and diastolic blood pressure readings), verified zero physiological contradictions, and landed on **5,177** clean records and **4,752** feature-engineered adult records with verified kidney biomarkers.
- **Missingness Handling:** Tracked moderate missingness in fields like `poverty_income_ratio` (**13.33%**) and initial blood pressure readings (**~11.49%**), using median/mode imputation and averaged blood pressure readings so usable clinical records aren't thrown away.

---

## 🔍 Exploratory Data Analysis

- **Correlation Heatmap Findings:** Mapped relationships across numeric clinical variables, vital signs, lab markers, and kidney indicators in a correlation heatmap, showing how age, blood pressure, HbA1c, and serum uric acid cluster together and relate to filtration and kidney damage indicators.
- **Silent vs. Aware & Healthy Comparisons:** Comparing `Undiagnosed CKD (Silent)`, `Diagnosed CKD (Aware)`, and `No CKD (Healthy Controls)` shows that silent cases already exhibit elevated systolic blood pressure, HbA1c, and serum uric acid levels compared to healthy controls.
- **Risk Factor & Utilization Patterns:** Across demographics, healthcare utilization, and binary risk factors (`taking_bp_meds`, `diagnosed_hypertension`, `has_cvd_history`, `told_had_diabetes`, `had_kidney_stones`), higher-risk clinical profiles and older age brackets show noticeably higher CKD burden.

<img width="1066" height="915" alt="image" src="https://github.com/user-attachments/assets/7db6f705-63e5-4a2a-bfe6-4f50be2d0bb7" />

*Correlation Heatmap*

---

## 🛠️ Feature Engineering

- **KDIGO & Stage Groupings:** Derived `ckd_stage_group` and `ckd_stage_label` (`CKD Stage 1` through `CKD Stage 5` vs. `Normal (No Damage)`) from KDIGO stages (`G1`–`G5` via 2021 CKD-EPI eGFR) and albuminuria tiers (`A1` normal: **4,098**; `A2` microalbuminuria: **539**; `A3` macroalbuminuria: **115**), rolling up into four KDIGO risk tiers (`Low Risk`: **3,850**; `Moderately Increased Risk`: **628**; `High Risk`: **172**; `Very High Risk`: **102**).
- **Clinical & Demographic Buckets:** Engineered `bp_category` (`Elevated BP (≥130/80)` vs. `Normal BP (<130/80)`), `hba1c_category` (`Normal (<5.7%)`, `Prediabetes (5.7–6.4%)`, `Diabetes (≥6.5%)`), sex-specific `uric_acid_category` (`> 7.0 mg/dL` for males, `> 6.0 mg/dL` for females), and `age_group` (`18–39 yrs`, `40–59 yrs`, `60+ yrs`).
- **Awareness & Blood Pressure Features:** Created `awareness_group` (`No CKD (Healthy Controls)`, `Undiagnosed CKD (Silent)`, `Diagnosed CKD (Aware)`) and clean averaged blood pressure features (`clean_systolic_bp`, `clean_diastolic_bp`) for consistent dashboard and modeling use.

---

## 📊 Statistical Analysis Insights

- **Cardiometabolic & Age Risk Drives CKD:** Age, blood pressure, and blood sugar/glycemic status stand out strongly in statistical comparisons and regression for CKD status, while healthcare visits remain common even among undiagnosed individuals.
- **Awareness Stays Low Until Later Stages:** Many adults with confirmed CKD are unaware of their condition—especially in earlier stages—showing that clinical recognition often happens late despite routine care contact.

---

## 📈 datavisualization

<img width="1920" height="1080" alt="ckd_slide_ckd_stage_1" src="https://github.com/user-attachments/assets/55c3afc9-b72c-4f33-bcc0-a79d0936bce5" />


- **Early-Stage Unawareness:** About **98.9%** of Stage 1 CKD patients and around **89.4%** of Stage 2 CKD patients did not know they had kidney disease. At stage 3 it dropped but was still high.
- **Age & Overall CKD Burden:** Overall CKD respondents skew heavily toward older adults, with prevalence rising sharply in older age groups compared to younger adults.
- **Elevated Cardiometabolic Markers in Silent CKD:** Undiagnosed CKD respondents already show elevated systolic blood pressure, HbA1c, and serum uric acid compared to healthy controls.

This is the link of the dashboard app for deeper exploration:

[CKD Dashboard](https://ckd-dashboard133.streamlit.app/)

---

## 🤖 Data Modeling

- **Feature Selection & Removing CKD Markers:** Selected accessible clinical, demographic, vital, and routine lab/risk features rather than direct kidney disease markers (such as eGFR, uACR, or KDIGO stage definitions) because including direct CKD-defining markers would just reflect circular correlation/definition rather than genuine early risk prediction before formal kidney staging tests are ordered.
- **Target & Screening Focus:** Built models solely to predict Chronic Kidney Disease (CKD) from patient vitals, routine labs, and clinical risk factors so clinics can screen routine or batch EMR records (such as up to 200 patient rows) for confirmatory eGFR and uACR testing.
- **Class Weighting & Threshold Tuning:** Addressed the **4.27:1** healthy-to-CKD imbalance using class-weighted training and adjustable probability cutoffs. For instance `gb_ckd_weighted` reaching **0.9834 recall** at threshold **0.123** (with **0.2011 precision**) makes it possible for silent cases to be caught. While follow-up volume can be tuned to clinic capacity.
- **Tree-Based Feature Importance:** Tree-based models align with exploratory findings by ranking age, HbA1c, systolic blood pressure, and serum uric acid among top predictors for early screening.
-  **Model Limitations:** High-recall screening cutoffs lower precision and increase false positives, meaning extra confirmatory lab work or follow-up calls if thresholds are set too low.

The link to the Silent CKD screener is below:

[Silent CKD Screener](https://silent-ckd-screener.streamlit.app/)

---

## 📁 Project Structure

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
## Using the CKD Screener App

[Silent CKD Screener](https://silent-ckd-screener.streamlit.app/)

### Single-Patient Screening Workflow

1. Open the **Single-Patient Screening** tab and enter the patient's vitals, routine lab values, demographics, and clinical risk factors.
2. Adjust **Watchlist Threshold** and **High Priority Threshold** in the sidebar if your clinic requires custom screening cutoffs.
3. Review the predicted CKD risk probability and assigned tier (**High Priority**, **Watchlist**, or **Routine**), along with the top contributing risk factors.
4. Use the screening tier to guide next steps. Like ordering confirmatory kidney tests (such as eGFR and uACR) for flagged patients or continuing routine follow-up.

### Batch Triage Workflow

1. Open the **Batch EMR Triage** tab and upload a `.csv`, `.xlsx`, or `.xls` cohort file.
2. Adjust **Watchlist Threshold** and **High Priority Threshold** in the sidebar if your screening workflow requires custom cutoffs.
3. Check the KPI summary metrics for **Total Patients**, **High Priority**, **Watchlist**, and **Routine**.
4. Select one or more tiers in the multi-select filter to inspect matching records in the table.
5. Download Excel workbooks (`.xlsx`) for your current filtered selection or individually for **High Priority**, **Watchlist**, and **Routine**.

🚀 Future Plans
- **SHAP Explainability:** Add SHAP explanations so clinicians can see which clinical features drove each patient's or subgroup's risk prediction.

- **2021–2023 Cohort Evaluation:** Evaluate the model on a 20% holdout split from the NHANES 2021–2023 cycle to test generalization on newer data.

- **RAG Knowledge Store:** The remaining 80% of the 2021–2023 patient group is saved in a central store along with new data that comes in later. This store is connected to a Retrieval-Augmented Generation (RAG) setup inside the app. When needed, the app pulls helpful reference examples from this setup to support its responses. Over time, patient patterns can shift and change how well the model works. Because of this, the prediction model would be checked and tuned again from time to time so it stays accurate.

