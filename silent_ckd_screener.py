import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

from ckd_triage_scorer import load_screening_bundle

st.set_page_config(page_title="Silent CKD Screener", layout="wide")

DEFAULT_CATEGORICAL_OPTIONS: dict[str, list[str]] = {
    "gender": ["Male", "Female"],
    "told_had_diabetes": ["No", "Yes", "Borderline"],
    "currently_taking_insulin": ["No", "Yes"],
    "diagnosed_hypertension": ["No", "Yes"],
    "taking_bp_meds": ["No", "Yes"],
    "has_cvd_history": ["No", "Yes"],
    "had_kidney_stones": ["No", "Yes"],
    "smoking_status": ["Never", "Former", "Current"],
    "general_health_status": [
        "Excellent",
        "Very good",
        "Good",
        "Fair",
        "Poor",
    ],
    "has_routine_care_place": ["No", "Yes"],
    "overnight_hospital_stay_12m": ["No", "Yes"],
}


def _extract_encoder_categories(pipeline: Any) -> dict[str, list[Any]]:
  """Pull learned categories per column from a fitted OneHotEncoder if present."""
  learned: dict[str, list[Any]] = {}
  steps = [pipeline]
  if hasattr(pipeline, "named_steps"):
    steps.extend(pipeline.named_steps.values())

  for step in steps:
    if isinstance(step, ColumnTransformer):
      for _, transformer, cols in step.transformers_:
        ohe = None
        if isinstance(transformer, OneHotEncoder):
          ohe = transformer
        elif hasattr(transformer, "named_steps"):
          ohe = next(
              (
                  t
                  for t in transformer.named_steps.values()
                  if isinstance(t, OneHotEncoder)
              ),
              None,
          )
        if ohe is not None and hasattr(ohe, "categories_"):
          col_list = (
              list(cols) if isinstance(cols, (list, tuple, pd.Index)) else [cols]
          )
          for col_name, cats in zip(col_list, ohe.categories_):
            learned[str(col_name)] = list(cats)
  return learned


def _assign_triage_tier(
    prob: float, watchlist_thresh: float, high_thresh: float
) -> str:
  if prob >= high_thresh:
    return "High Priority"
  if prob >= watchlist_thresh:
    return "Watchlist"
  return "Routine"


def _score_patients_df(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    watchlist_thresh: float,
    high_thresh: float,
) -> pd.DataFrame:
  feature_cols: list[str] = bundle.get("feature_cols", list(df.columns))
  working_df = df.copy()

  for col in feature_cols:
    if col not in working_df.columns:
      working_df[col] = np.nan

  X = working_df[feature_cols]
  pipeline = bundle["pipeline"]
  probs = pipeline.predict_proba(X)[:, 1]

  out = df.copy()
  out["ckd_risk_prob"] = probs
  out["triage_tier"] = [
      _assign_triage_tier(float(p), watchlist_thresh, high_thresh)
      for p in probs
  ]
  return out


@st.cache_resource
def _cached_bundle(bundle_path_str: str) -> dict[str, Any]:
  return load_screening_bundle(Path(bundle_path_str))


# --- SIDEBAR ---
st.sidebar.title("Screening Controls")
bundle_path = st.sidebar.text_input(
    "Bundle Path", value="ckd_screening_bundle.joblib"
)

try:
  bundle = _cached_bundle(bundle_path)
except Exception as exc:
  st.error(f"Failed to load screening bundle '{bundle_path}': {exc}")
  st.stop()

default_watchlist = float(bundle.get("watchlist_threshold", 0.12))
default_high = float(bundle.get("high_threshold", 0.30))

st.sidebar.subheader("Two-Tier Thresholds")
watchlist_threshold = st.sidebar.slider(
    "Watchlist Threshold (High-Recall Floor)",
    min_value=0.01,
    max_value=0.90,
    value=float(np.clip(default_watchlist, 0.01, 0.90)),
    step=0.01,
)
high_threshold = st.sidebar.slider(
    "High Priority Threshold (Confirmatory Lab Cutoff)",
    min_value=0.05,
    max_value=0.99,
    value=float(
        np.clip(max(default_high, watchlist_threshold + 0.01), 0.05, 0.99)
    ),
    step=0.01,
)

st.sidebar.info(
    f"**High Priority:** prob >= {high_threshold:.3f}\n\n"
    f"**Watchlist:** {watchlist_threshold:.3f} <= prob < {high_threshold:.3f}\n\n"
    f"**Routine:** prob < {watchlist_threshold:.3f}"
)

with st.sidebar.expander("What Do These Risk Groups Mean?", expanded=False):
  st.markdown(
      "- **High Priority:** Risk score is at or above the High Priority cutoff. "
      "Send the patient for prompt lab tests (like urine albumin and blood "
      "creatinine/eGFR) and doctor review.\n"
      "- **Watchlist:** Risk score is between the Watchlist and High Priority "
      "cutoffs. Keep a closer eye on the patient, check risk factors or past "
      "results, and book an earlier follow-up.\n"
      "- **Routine:** Risk score is below the Watchlist cutoff. Stick to normal "
      "checkups and regular screening.\n\n"
      "*This tool helps sort risk—it does not diagnose CKD on its own.*"
  )

# --- MAIN TABS ---
st.title("Silent CKD Screener")

with st.expander(
    "Clinician Guide: How to Use the Silent CKD Screener", expanded=False
):
  st.markdown("""
### How to Use This App in Clinical Workflow
1. **Set Triage Thresholds (Sidebar):** Adjust the **Watchlist** and **High Priority** probability cutoffs if needed to fit your clinic's screening sensitivity and follow-up capacity.
2. **Batch EMR Triage:** Upload a CSV or Excel cohort file to score multiple patients at once, filter by triage tier (**High Priority**, **Watchlist**, **Routine**), and download Excel lists for follow-up.
3. **Single Patient Quick Check:** Enter an individual patient's clinical and demographic fields and click **Compute CKD Screening Risk** to view their estimated risk probability and triage tier.
4. **Apply Clinical Judgment:** Use risk scores and triage tiers to prioritize screening and follow-up. Confirm kidney function and albuminuria with standard lab tests and clinical evaluation before making a diagnosis.
""")

tab_batch, tab_single = st.tabs(
    ["Batch EMR Triage", "Single Patient Quick Check"]
)

# --- TAB 1: BATCH EMR TRIAGE ---
with tab_batch:
  st.write(
      "Upload a CSV or Excel cohort file to run two-tier CKD screening triage."
  )
  uploaded_file = st.file_uploader(
      "Upload Patient Cohort", type=["csv", "xlsx", "xls"]
  )

  if uploaded_file is not None:
    try:
      if uploaded_file.name.lower().endswith(".csv"):
        cohort_df = pd.read_csv(uploaded_file)
      else:
        cohort_df = pd.read_excel(uploaded_file)

      scored_df = _score_patients_df(
          cohort_df, bundle, watchlist_threshold, high_threshold
      )

      counts = scored_df["triage_tier"].value_counts()
      high_count = int(counts.get("High Priority", 0))
      watch_count = int(counts.get("Watchlist", 0))
      routine_count = int(counts.get("Routine", 0))

      c1, c2, c3, c4 = st.columns(4)
      c1.metric("Total Patients", len(scored_df))
      c2.metric("High Priority", high_count)
      c3.metric("Watchlist", watch_count)
      c4.metric("Routine", routine_count)

      tier_options = ["High Priority", "Watchlist", "Routine"]
      selected_tiers = st.multiselect(
          "Filter by Triage Tier",
          options=tier_options,
          default=tier_options,
      )

      if selected_tiers:
        filtered_df = scored_df[scored_df["triage_tier"].isin(selected_tiers)]
      else:
        filtered_df = scored_df.iloc[0:0]

      st.dataframe(filtered_df, use_container_width=True)

      def _to_excel_bytes(df_to_export: pd.DataFrame) -> bytes:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
          df_to_export.to_excel(writer, index=False, sheet_name="Triage")
        return buffer.getvalue()

      d1, d2, d3, d4 = st.columns(4)
      with d1:
        st.download_button(
            label="Download Filtered Selection (.xlsx)",
            data=_to_excel_bytes(filtered_df),
            file_name="ckd_filtered_triage.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
      with d2:
        st.download_button(
            label="Download High Priority (.xlsx)",
            data=_to_excel_bytes(
                scored_df[scored_df["triage_tier"] == "High Priority"]
            ),
            file_name="ckd_high_priority.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
      with d3:
        st.download_button(
            label="Download Watchlist (.xlsx)",
            data=_to_excel_bytes(
                scored_df[scored_df["triage_tier"] == "Watchlist"]
            ),
            file_name="ckd_watchlist.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
      with d4:
        st.download_button(
            label="Download Routine (.xlsx)",
            data=_to_excel_bytes(
                scored_df[scored_df["triage_tier"] == "Routine"]
            ),
            file_name="ckd_routine.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except Exception as exc:
      st.error(f"Batch scoring error: {exc}")

# --- TAB 2: SINGLE PATIENT QUICK CHECK ---
with tab_single:
  st.write("Enter values for a single patient to compute CKD screening risk.")
  feature_cols: list[str] = bundle.get("feature_cols", [])
  categorical_set = set(bundle.get("categorical_cols", [])) | set(
      DEFAULT_CATEGORICAL_OPTIONS.keys()
  )
  learned_cats = _extract_encoder_categories(bundle["pipeline"])

  if not feature_cols:
    st.warning("No feature columns found in the screening bundle.")
  else:
    inputs: dict[str, Any] = {}
    cols = st.columns(3)

    for idx, col_name in enumerate(feature_cols):
      target_col = cols[idx % 3]
      with target_col:
        if col_name in categorical_set:
          options = learned_cats.get(
              col_name, DEFAULT_CATEGORICAL_OPTIONS.get(col_name, [])
          )
          if options:
            choice_list = [""] + [str(opt) for opt in options]
            selected = st.selectbox(
                label=col_name,
                options=choice_list,
                index=0,
                key=f"single_{col_name}",
            )
            inputs[col_name] = selected if selected != "" else np.nan
          else:
            inputs[col_name] = st.text_input(
                label=col_name, value="", key=f"single_{col_name}"
            )
        else:
          inputs[col_name] = st.number_input(
              label=col_name,
              value=0.0,
              format="%.4f",
              key=f"single_{col_name}",
          )

    if st.button("Compute CKD Screening Risk", type="primary"):
      try:
        patient_df = pd.DataFrame([inputs], columns=feature_cols)
        scored_single = _score_patients_df(
            patient_df, bundle, watchlist_threshold, high_threshold
        )
        prob = float(scored_single.loc[0, "ckd_risk_prob"])
        tier = str(scored_single.loc[0, "triage_tier"])

        m1, m2 = st.columns(2)
        m1.metric("Estimated CKD Risk Probability", f"{prob:.4f}")
        m2.metric("Triage Tier", tier)
      except Exception as exc:
        st.error(f"Single-patient scoring error: {exc}")