import logging
import sqlite3
import sys
import time
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

# ==============================================================================
# LOGGING CONFIGURATION
# ==============================================================================
LOG_FILE = "nhanes_ckd_etl.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(filename)s:%(lineno)d] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("NHANES_CKD_ETL")

# ==============================================================================
# CONFIGURATION & RECENT CYCLE ENDPOINTS (2017-2018 / '_J')
# ==============================================================================
DB_NAME = "chronic_kidney_disease_recent.db"
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"

SOURCES: Dict[str, str] = {
    "biochemistry_lab": f"{BASE_URL}BIOPRO_J.XPT",    # Serum creatinine, BUN, uric acid
    "urine_albumin_lab": f"{BASE_URL}ALB_CR_J.XPT",   # Urine albumin & creatinine (ACR)
    "glycohemoglobin_lab": f"{BASE_URL}GHB_J.XPT",    # Glycohemoglobin HbA1c
    "body_measures": f"{BASE_URL}BMX_J.XPT",          # Body Mass Index (BMI), height, weight, waist circumference
    "blood_pressure": f"{BASE_URL}BPX_J.XPT",         # Blood pressure exam readings
    "demographics": f"{BASE_URL}DEMO_J.XPT",          # Age, gender, survey weights
    "kidney_conditions": f"{BASE_URL}KIQ_U_J.XPT",    # Dedicated kidney conditions questionnaire
    "diabetes_conditions": f"{BASE_URL}DIQ_J.XPT",    # Diabetes questionnaire
}

SCHEMA_RENAMES: Dict[str, Dict[str, str]] = {
    # =========================================================================
    # BIOCHEMISTRY LAB (BIOPRO_J.XPT)
    # =========================================================================
    "biochemistry_lab": {
        "SEQN": "respondent_id",
        "LBXSCR": "serum_creatinine_mg_dl",    # Continuous (mg/dL) - baseline marker for eGFR calculation
        "LBDSBUS": "blood_urea_nitrogen_mg_dl", # Continuous (mg/dL) - blood urea nitrogen clearance
        "LBXSUA": "serum_uric_acid_mg_dl",      # Continuous (mg/dL) - hyperuricemia & gout risk
        "LBXSTP": "total_serum_protein_g_dl",   # Continuous (g/dL) - nutritional & oncotic pressure status
        "LBXSAL": "serum_albumin_g_dl",         # Continuous (g/dL) - serum protein synthesis marker
        "LBDSGLSI": "serum_glucose_mmol_l",     # Continuous (mmol/L) - glycemic control marker
    },

    # =========================================================================
    # URINE ALBUMIN & CREATININE LAB (ALB_CR_J.XPT)
    # =========================================================================
    "urine_albumin_lab": {
        "SEQN": "respondent_id",
        "URXUMA": "urine_albumin_ug_ml",                  # Continuous (ug/mL) - spot urine albumin concentration
        "URXUCR": "urine_creatinine_mg_dl",               # Continuous (mg/dL) - spot urine creatinine concentration
        "URDACT": "urine_albumin_creatinine_ratio_mg_g",  # Continuous (mg/g) - ACR: <30 (Normal), 30-300 (Microalbuminuria), >300 (Macroalbuminuria)
    },

    # =========================================================================
    # GLYCOHEMOGLOBIN LAB (GHB_J.XPT)
    # =========================================================================
    "glycohemoglobin_lab": {
        "SEQN": "respondent_id",
        "LBXGH": "glycohemoglobin_hba1c_pct",  # Continuous (%) - <5.7% (Normal), 5.7-6.4% (Prediabetes), >=6.5% (Diabetes)
    },

    # =========================================================================
    # BODY MEASURES EXAMINATION (BMX_J.XPT)
    # =========================================================================
    "body_measures": {
        "SEQN": "respondent_id",
        "BMXBMI": "body_mass_index_kg_m2",    # Continuous (kg/m^2) - Body Mass Index
        "BMXWT": "weight_kg",                 # Continuous (kg) - Measured body weight
        "BMXHT": "standing_height_cm",        # Continuous (cm) - Measured standing height
        "BMXWAIST": "waist_circumference_cm", # Continuous (cm) - Abdominal obesity / central adiposity marker
    },

    # =========================================================================
    # BLOOD PRESSURE EXAMINATION (BPX_J.XPT)
    # =========================================================================
    "blood_pressure": {
        "SEQN": "respondent_id",
        "BPXSY1": "systolic_bp_reading_1",   # Continuous (mmHg) - First automated systolic reading
        "BPXDI1": "diastolic_bp_reading_1",  # Continuous (mmHg) - First automated diastolic reading
        "BPXSY2": "systolic_bp_reading_2",   # Continuous (mmHg) - Second automated systolic reading
        "BPXDI2": "diastolic_bp_reading_2",  # Continuous (mmHg) - Second automated diastolic reading
        "BPXPLS": "pulse_heart_rate_bpm",    # Continuous (beats/min) - 60-second resting radial pulse
    },

    # =========================================================================
    # DEMOGRAPHICS (DEMO_J.XPT)
    # =========================================================================
    "demographics": {
        "SEQN": "respondent_id",
        # Biological sex assigned at screening
        # 1 = Male
        # 2 = Female
        "RIAGENDR": "gender",

        # Participant age at examination in years
        # 0 to 79 = Actual age in single years
        # 80 = Top-coded value representing participants 80 years of age or older
        "RIDAGEYR": "age_years",

        # CDC standardized 6-category race and Hispanic origin variable
        # 1 = Mexican American
        # 2 = Other Hispanic
        # 3 = Non-Hispanic White
        # 4 = Non-Hispanic Black
        # 6 = Non-Hispanic Asian
        # 7 = Other Race - Including Multi-Racial
        "RIDRETH3": "race_ethnicity",

        # Highest education level completed (adults aged 20+)
        # 1 = Less than 9th grade
        # 2 = 9-11th grade (Includes 12th grade with no diploma)
        # 3 = High school graduate / GED or equivalent
        # 4 = Some college or AA degree
        # 5 = College graduate or above
        # 7 = Refused
        # 9 = Don't Know
        "DMDEDUC2": "education_level",

        # Ratio of family income to poverty guidelines (PIR)
        # 0.00 to 4.99 = Continuous ratio score (<1.00 indicates below federal poverty line)
        # 5.00 = Top-coded value for family income >= 5.00 times poverty threshold
        "INDFMPIR": "poverty_income_ratio",

        "SDMVPSU": "sampling_strata_psu",       # Continuous integer - Masked primary sampling unit for survey design
        "SDMVSTRA": "sampling_strata_stratum",  # Continuous integer - Masked pseudo-stratum for complex variance estimation
        "WTMEC2YR": "mec_exam_survey_weight",   # Continuous float - Full-sample 2-year Mobile Examination Center weight
    },

    # =========================================================================
    # KIDNEY CONDITIONS QUESTIONNAIRE (KIQ_U_J.XPT)
    # =========================================================================
    "kidney_conditions": {
        "SEQN": "respondent_id",
        # Has a doctor or other health professional ever told you that you had weak or failing kidneys?
        # 1 = Yes
        # 2 = No
        # 7 = Refused
        # 9 = Don't Know
        "KIQ022": "told_failing_kidneys",

        # In the past 12 months, have you received kidney dialysis?
        # 1 = Yes
        # 2 = No
        # 7 = Refused
        # 9 = Don't Know
        "KIQ026": "received_kidney_dialysis_past_12mo",

        # Have you ever had a kidney stone?
        # 1 = Yes
        # 2 = No
        # 7 = Refused
        # 9 = Don't Know
        "KIQ042": "had_kidney_stones",
    },

    # =========================================================================
    # DIABETES QUESTIONNAIRE (DIQ_J.XPT)
    # =========================================================================
    "diabetes_conditions": {
        "SEQN": "respondent_id",
        # Doctor told you have diabetes (excluding gestational)
        # 1 = Yes
        # 2 = No
        # 3 = Borderline / Prediabetes
        # 7 = Refused
        # 9 = Don't Know
        "DIQ010": "told_had_diabetes",

        # Are you now taking insulin?
        # 1 = Yes
        # 2 = No
        # 7 = Refused
        # 9 = Don't Know
        "DIQ050": "currently_taking_insulin",
    },
}

# ==============================================================================
# CATEGORICAL CODEBOOK DECODING DICTIONARIES
# ==============================================================================
VALUE_MAPPINGS: Dict[str, Dict[Any, str]] = {
    "gender": {
        1.0: "Male",
        2.0: "Female",
    },
    "race_ethnicity": {
        1.0: "Mexican American",
        2.0: "Other Hispanic",
        3.0: "Non-Hispanic White",
        4.0: "Non-Hispanic Black",
        6.0: "Non-Hispanic Asian",
        7.0: "Other Race - Including Multi-Racial",
    },
    "education_level": {
        1.0: "Less than 9th grade",
        2.0: "9-11th grade (Includes 12th grade with no diploma)",
        3.0: "High school graduate / GED or equivalent",
        4.0: "Some college or AA degree",
        5.0: "College graduate or above",
        7.0: "Refused",
        9.0: "Don't Know",
    },
    "told_failing_kidneys": {
        1.0: "Yes",
        2.0: "No",
        7.0: "Refused",
        9.0: "Don't Know",
    },
    "received_kidney_dialysis_past_12mo": {
        1.0: "Yes",
        2.0: "No",
        7.0: "Refused",
        9.0: "Don't Know",
    },
    "had_kidney_stones": {
        1.0: "Yes",
        2.0: "No",
        7.0: "Refused",
        9.0: "Don't Know",
    },
    "told_had_diabetes": {
        1.0: "Yes",
        2.0: "No",
        3.0: "Borderline / Prediabetes",
        7.0: "Refused",
        9.0: "Don't Know",
    },
    "currently_taking_insulin": {
        1.0: "Yes",
        2.0: "No",
        7.0: "Refused",
        9.0: "Don't Know",
    },
}


# ==============================================================================
# ETL FUNCTIONS
# ==============================================================================
def extract(table_name: str, url: str) -> pd.DataFrame:
    """Extracts SAS transport (.XPT) file directly from CDC into memory."""
    logger.info(f"Extracting '{table_name}' from: {url}")
    start_time = time.time()
    try:
        df = pd.read_sas(url, format="xport", encoding="latin-1")
        elapsed = time.time() - start_time
        logger.info(
            f"Extraction successful for '{table_name}': {df.shape[0]} rows, "
            f"{df.shape[1]} cols in {elapsed:.2f}s"
        )
        return df
    except Exception:
        logger.error(f"Extraction failed for '{table_name}' at {url}", exc_info=True)
        raise


def transform(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Filters targeted variables, maps descriptive column names and values, and casts keys."""
    logger.info(f"Transforming table: '{table_name}'")
    mapping = SCHEMA_RENAMES.get(table_name, {})

    # Detect missing expected columns
    expected_cols = set(mapping.keys())
    available_cols = set(df.columns)
    missing_cols = expected_cols - available_cols
    if missing_cols:
        logger.warning(
            f"Table '{table_name}' is missing expected CDC columns: {missing_cols}"
        )

    matched_cols = [c for c in mapping.keys() if c in available_cols]
    if not matched_cols:
        logger.error(f"No configured columns found in '{table_name}' dataframe.")
        raise ValueError(f"No matching columns for table '{table_name}'")

    df_transformed = df[matched_cols].rename(columns=mapping).copy()

    # Primary key validation & cast
    if "respondent_id" in df_transformed.columns:
        if df_transformed["respondent_id"].isnull().any():
            null_count = df_transformed["respondent_id"].isnull().sum()
            logger.warning(
                f"Dropping {null_count} rows with null respondent_id in '{table_name}'"
            )
            df_transformed = df_transformed.dropna(subset=["respondent_id"])
        df_transformed["respondent_id"] = df_transformed["respondent_id"].astype(int)
    else:
        logger.critical(f"'respondent_id' (SEQN) missing in transformed table '{table_name}'!")

    # Value Decoding: Convert coded observations to explicit clinical text
    for col, value_map in VALUE_MAPPINGS.items():
        if col in df_transformed.columns:
            df_transformed[col] = df_transformed[col].map(value_map).fillna(df_transformed[col])
            logger.debug(f"Decoded coded observations for column: '{col}'")

    # Clinical Categorization: KDIGO Albuminuria Staging
    if table_name == "urine_albumin_lab" and "urine_albumin_creatinine_ratio_mg_g" in df_transformed.columns:
        acr = df_transformed["urine_albumin_creatinine_ratio_mg_g"]
        conditions = [
            acr < 30.0,
            (acr >= 30.0) & (acr <= 300.0),
            acr > 300.0,
        ]
        choices = ["A1_Normal", "A2_Microalbuminuria", "A3_Macroalbuminuria"]
        df_transformed["kdigo_albuminuria_stage"] = np.select(conditions, choices, default=None)

    # Clinical Categorization: Body Mass Index (BMI) Categories
    if table_name == "body_measures" and "body_mass_index_kg_m2" in df_transformed.columns:
        bmi = df_transformed["body_mass_index_kg_m2"]
        conditions = [
            bmi < 18.5,
            (bmi >= 18.5) & (bmi < 25.0),
            (bmi >= 25.0) & (bmi < 30.0),
            bmi >= 30.0,
        ]
        choices = ["Underweight", "Normal", "Overweight", "Obese"]
        df_transformed["bmi_category"] = np.select(conditions, choices, default=None)

    logger.info(
        f"Transformation complete for '{table_name}': Stored shape {df_transformed.shape}"
    )
    return df_transformed


def load(df: pd.DataFrame, table_name: str, conn: sqlite3.Connection) -> None:
    """Loads DataFrame into SQLite table with replacement."""
    logger.info(f"Loading '{table_name}' ({len(df)} rows) into database '{DB_NAME}'")
    start_time = time.time()
    try:
        df.to_sql(name=table_name, con=conn, if_exists="replace", index=False)
        elapsed = time.time() - start_time
        logger.info(f"Successfully loaded '{table_name}' in {elapsed:.2f}s")
    except Exception:
        logger.error(f"Failed to load table '{table_name}' into SQLite database", exc_info=True)
        raise


# ==============================================================================
# PIPELINE ORCHESTRATION
# ==============================================================================
def run_etl() -> None:
    pipeline_start = time.time()
    logger.info("==================================================")
    logger.info("STARTING RECENT (2017-2018) NHANES CKD ETL PIPELINE")
    logger.info("==================================================")

    conn: Optional[sqlite3.Connection] = None

    try:
        conn = sqlite3.connect(DB_NAME)
        logger.info(f"Connected to SQLite database: {DB_NAME}")

        # Process all configured sources
        for table_key, endpoint in SOURCES.items():
            logger.info(f"--- Processing Source: {table_key} ---")
            raw_data = extract(table_key, endpoint)
            clean_data = transform(raw_data, table_key)
            load(clean_data, table_key, conn)

        # Build B-tree indexes on primary keys
        logger.info("Building B-tree indexes on respondent_id across all tables...")
        cursor = conn.cursor()
        for table_key in SOURCES.keys():
            cursor.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_key}_resp_id ON {table_key} (respondent_id);"
            )
        conn.commit()
        logger.info("Database indexing completed.")

        total_time = time.time() - pipeline_start
        logger.info("==================================================")
        logger.info(f"RECENT CKD ETL COMPLETED SUCCESSFULLY in {total_time:.2f}s")
        logger.info(f"Database: '{DB_NAME}' | Log file: '{LOG_FILE}'")
        logger.info("==================================================")

    except Exception as exc:
        if conn:
            conn.rollback()
            logger.warning("Database transaction rolled back due to error.")
        logger.critical(f"ETL Pipeline terminated abnormally: {exc}", exc_info=True)
        sys.exit(1)
    finally:
        if conn:
            conn.close()
            logger.info("Database connection closed.")


if __name__ == "__main__":
    run_etl()