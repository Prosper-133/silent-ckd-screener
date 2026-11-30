from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

TIER_ORDER = {"High Priority": 0, "Watchlist": 1, "Routine": 2}


def _load_bundle_with_compat(path: Path) -> Any:
  """Load a joblib bundle with fallback compatibility for MT19937 unpickling."""
  try:
    return joblib.load(path)
  except ValueError as exc:
    msg = str(exc)
    if "MT19937" not in msg and "BitGenerator" not in msg:
      raise

    from numpy.random import MT19937
    import numpy.random._pickle as np_pickle

    if hasattr(np_pickle, "BitGenerators") and isinstance(
        np_pickle.BitGenerators, dict
    ):
      np_pickle.BitGenerators["MT19937"] = MT19937

    def _bit_generator_ctor(bit_generator_name="MT19937"):
      if bit_generator_name is MT19937 or bit_generator_name == "MT19937":
        return MT19937
      if isinstance(bit_generator_name, type):
        return bit_generator_name
      if (
          hasattr(np_pickle, "BitGenerators")
          and bit_generator_name in np_pickle.BitGenerators
      ):
        return np_pickle.BitGenerators[bit_generator_name]
      raise ValueError(
          f"{bit_generator_name} is not a known BitGenerator module."
      )

    np_pickle.__bit_generator_ctor = _bit_generator_ctor
    return joblib.load(path)


def load_screening_bundle(
    bundle_path: str | Path = "ckd_screening_bundle.joblib",
) -> dict[str, Any]:
  """Load and validate the saved CKD screening bundle."""
  path = Path(bundle_path)
  if not path.exists():
    raise FileNotFoundError(f"Bundle not found at: {path.resolve()}")

  bundle = _load_bundle_with_compat(path)
  pipeline = bundle.get("pipeline")
  if isinstance(pipeline, dict):
    pipeline = next(
        (v for v in pipeline.values() if hasattr(v, "predict_proba")), None
    )

  if pipeline is None or not hasattr(pipeline, "predict_proba"):
    raise TypeError(
        "Bundle 'pipeline' must be a fitted estimator/pipeline with"
        " predict_proba."
    )

  feature_cols = bundle.get("feature_cols")
  if not feature_cols:
    raise ValueError("Bundle is missing 'feature_cols'.")

  return {
      "model_name": bundle.get("model_name", "gb_ckd_weighted"),
      "pipeline": pipeline,
      "feature_cols": list(feature_cols),
      "numeric_cols": list(bundle.get("numeric_cols", [])),
      "categorical_cols": list(bundle.get("categorical_cols", [])),
      "best_params": bundle.get("best_params", {}),
      "metrics": bundle.get("metrics", {}),
      "high_threshold": float(bundle.get("high_threshold", 0.300)),
      "watchlist_threshold": float(bundle.get("watchlist_threshold", 0.123)),
  }

def assign_two_tier_triage(
    probs: np.ndarray | pd.Series,
    high_threshold: float = 0.300,
    watchlist_threshold: float = 0.123,
) -> pd.Series:
  """Map predicted CKD probabilities into High Priority, Watchlist, or Routine."""
  if watchlist_threshold >= high_threshold:
    raise ValueError(
        "watchlist_threshold must be strictly less than high_threshold."
    )

  prob_arr = np.asarray(probs, dtype=float)
  conditions = [
      prob_arr >= high_threshold,
      (prob_arr >= watchlist_threshold) & (prob_arr < high_threshold),
  ]
  choices = ["High Priority", "Watchlist"]
  return pd.Series(np.select(conditions, choices, default="Routine"))


def score_patient_dataframe(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    high_threshold: float | None = None,
    watchlist_threshold: float | None = None,
    id_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
  """Score a DataFrame of patients and return sorted predictions + summary stats."""
  high_t = (
      float(high_threshold)
      if high_threshold is not None
      else bundle["high_threshold"]
  )
  watch_t = (
      float(watchlist_threshold)
      if watchlist_threshold is not None
      else bundle["watchlist_threshold"]
  )
  feature_cols = bundle["feature_cols"]
  pipeline = bundle["pipeline"]

  missing_cols = [c for c in feature_cols if c not in df.columns]
  if missing_cols:
    raise ValueError(
        f"Missing {len(missing_cols)} required feature column(s): {missing_cols}"
    )

  X_input = df[feature_cols].copy()
  probs = pipeline.predict_proba(X_input)[:, 1]
  tiers = assign_two_tier_triage(
      probs, high_threshold=high_t, watchlist_threshold=watch_t
  )

  scored = df.copy()
  scored["ckd_risk_prob"] = np.round(probs, 4)
  scored["triage_tier"] = tiers.values
  scored["screen_flag"] = (probs >= watch_t).astype(int)

  scored["_rank"] = scored["triage_tier"].map(TIER_ORDER)
  scored = (
      scored.sort_values(
          by=["_rank", "ckd_risk_prob"], ascending=[True, False]
      )
      .drop(columns=["_rank"])
      .reset_index(drop=True)
  )

  # Put key screening columns up front for easy clinic/research review
  front_cols = [
      c
      for c in [id_col, "triage_tier", "ckd_risk_prob", "screen_flag"]
      if c and c in scored.columns
  ]
  other_cols = [c for c in scored.columns if c not in front_cols]
  scored = scored[front_cols + other_cols]

  counts = (
      scored["triage_tier"]
      .value_counts()
      .reindex(["High Priority", "Watchlist", "Routine"], fill_value=0)
      .to_dict()
  )

  summary = {
      "total_patients": int(len(scored)),
      "high_priority_count": int(counts["High Priority"]),
      "watchlist_count": int(counts["Watchlist"]),
      "routine_count": int(counts["Routine"]),
      "total_flagged": int(counts["High Priority"] + counts["Watchlist"]),
      "high_threshold": high_t,
      "watchlist_threshold": watch_t,
  }
  return scored, summary


def screen_emr_file(
    file_path: str | Path,
    bundle_path: str | Path = "ckd_screening_bundle.joblib",
    sheet_name: str | int = 0,
    high_threshold: float | None = None,
    watchlist_threshold: float | None = None,
    id_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
  """Load a CSV or Excel batch file and run two-tier CKD screening."""
  path = Path(file_path)
  if path.suffix.lower() in {".xlsx", ".xls"}:
    raw_df = pd.read_excel(path, sheet_name=sheet_name)
  elif path.suffix.lower() == ".csv":
    raw_df = pd.read_csv(path)
  else:
    raise ValueError(f"Unsupported file format: {path.suffix}")

  bundle = load_screening_bundle(bundle_path)
  return score_patient_dataframe(
      df=raw_df,
      bundle=bundle,
      high_threshold=high_threshold,
      watchlist_threshold=watchlist_threshold,
      id_col=id_col,
  )