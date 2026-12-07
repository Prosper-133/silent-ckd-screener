import base64
import io
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & COMPACT + MOBILE-RESPONSIVE CLINICAL STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Silent CKD Clinical Explorer (NHANES)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Remove Streamlit's floating top header bar so it never clips the title */
    header[data-testid="stHeader"] {
        display: none !important;
    }

    /* Compact Desktop Viewport Fit (14-inch Laptop Above-the-Fold) */
    .block-container {
        padding-top: 0.85rem !important;
        padding-bottom: 1.2rem !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
        max-width: 1480px;
    }

    /* Compact Header */
    .dash-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: baseline;
        margin-top: 0.25rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.3rem;
    }
    .dash-title {
        font-size: 1.35rem !important;
        font-weight: 800 !important;
        color: #0F172A !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.3 !important;
    }
    .dash-sub { font-size: 0.78rem; color: #64748B; }

    /* Plain-Language Guide Strip */
    .plain-guide {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0077FF;
        border-radius: 6px;
        padding: 5px 12px;
        margin-bottom: 0.45rem;
        font-size: 0.79rem;
        color: #1E293B;
        line-height: 1.35;
    }
    .plain-guide-healthy {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #10B981;
        border-radius: 6px;
        padding: 5px 12px;
        margin-bottom: 0.45rem;
        font-size: 0.79rem;
        color: #1E293B;
        line-height: 1.35;
    }

    /* Compact KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
        border: 1px solid #BFDBFE;
        border-left: 5px solid #0077FF;
        border-radius: 8px;
        padding: 8px 14px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-card-healthy {
        background: linear-gradient(135deg, #F0FDF4 0%, #ECFDF5 100%);
        border: 1px solid #A7F3D0;
        border-left: 5px solid #10B981;
        border-radius: 8px;
        padding: 8px 14px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-title { font-size: 0.72rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 1.45rem; font-weight: 800; color: #0F172A; line-height: 1.15; margin: 2px 0; }
    .kpi-sub { font-size: 0.75rem; color: #0077FF; font-weight: 600; }

    /* Tri-Split Healthy Baseline Mini-Cards */
    .tri-kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        height: 100%;
    }
    .mini-kpi-healthy {
        background: linear-gradient(135deg, #F0FDF4 0%, #ECFDF5 100%);
        border: 1px solid #A7F3D0;
        border-top: 3px solid #10B981;
        border-radius: 8px;
        padding: 7px 8px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .mini-kpi-title { font-size: 0.65rem; font-weight: 700; color: #334155; text-transform: uppercase; letter-spacing: 0.02em; line-height: 1.2; }
    .mini-kpi-value { font-size: 1.22rem; font-weight: 800; color: #0F172A; line-height: 1.15; margin: 2px 0; }
    .mini-kpi-sub { font-size: 0.67rem; color: #059669; font-weight: 600; line-height: 1.15; }

    /* Card Styling */
    .card-title { font-size: 0.90rem; font-weight: 700; color: #0F172A; margin-bottom: 2px; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: 0.55rem 0.75rem !important;
    }

    /* Radio Buttons Wrapping for Laptop & Mobile */
    div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.25rem 0.65rem;
    }
    div[role="radiogroup"] label p {
        font-size: 0.80rem !important;
    }

    /* Mobile Responsiveness (Phones & Small Tablets <= 768px) */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.75rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
        }
        .dash-title { font-size: 1.12rem !important; }
        .dash-sub { font-size: 0.72rem; margin-top: 2px; }
        .kpi-card, .kpi-card-healthy { margin-bottom: 0.45rem; padding: 10px 12px; }
        .kpi-value { font-size: 1.35rem; }
        .tri-kpi-grid { grid-template-columns: 1fr; gap: 6px; margin-bottom: 0.45rem; }
        .mini-kpi-healthy { padding: 8px 12px; }
        .kidney-stage-box { height: 290px !important; }
        div[role="radiogroup"] { gap: 0.35rem 0.5rem; }
        div[role="radiogroup"] label p { font-size: 0.78rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. DATA LOADING & FEATURE DERIVATION
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "ckd_img"


@st.cache_data
def load_data(path: str | None = None) -> pd.DataFrame:
  data_path = (
      Path(path) if path else (BASE_DIR / "nhanes_2017_2018_ckd_dashboard.xlsx")
  )
  df = pd.read_excel(data_path)

  if "kdigo_g_stage" in df.columns:
    stage_map = {
        "G1": "CKD Stage 1",
        "G2": "CKD Stage 2",
        "G3a": "CKD Stage 3",
        "G3b": "CKD Stage 3",
        "G4": "CKD Stage 4",
        "G5": "CKD Stage 5",
    }
    df["ckd_stage_group"] = df["kdigo_g_stage"].map(stage_map).fillna("CKD Stage 1")
  elif "egfr_2021" in df.columns:
    conds = [
        df["egfr_2021"] >= 90,
        df["egfr_2021"].between(60, 89.999),
        df["egfr_2021"].between(30, 59.999),
        df["egfr_2021"].between(15, 29.999),
        df["egfr_2021"] < 15,
    ]
    choices = [
        "CKD Stage 1",
        "CKD Stage 2",
        "CKD Stage 3",
        "CKD Stage 4",
        "CKD Stage 5",
    ]
    df["ckd_stage_group"] = np.select(conds, choices, default="CKD Stage 1")
  else:
    df["ckd_stage_group"] = "CKD Stage 1"

  df["ckd_stage_label"] = np.where(
      df["ckd_status"] == "CKD", df["ckd_stage_group"], "Normal (No Damage)"
  )

  df["bp_category"] = np.where(
      (df["clean_systolic_bp"] >= 130) | (df["clean_diastolic_bp"] >= 80),
      "Elevated BP (≥130/80)",
      "Normal BP (<130/80)",
  )
  df["hba1c_category"] = (
      pd.cut(
          df["glycohemoglobin_hba1c_pct"],
          bins=[0, 5.69, 6.49, 25],
          labels=[
              "Normal (<5.7%)",
              "Prediabetes (5.7–6.4%)",
              "Diabetes (≥6.5%)",
          ],
      )
      .astype(str)
      .replace("nan", np.nan)
  )

  df["uric_acid_category"] = np.where(
      ((df["gender"] == "Male") & (df["serum_uric_acid_mg_dl"] > 7.0))
      | ((df["gender"] == "Female") & (df["serum_uric_acid_mg_dl"] > 6.0)),
      "High Uric Acid",
      "Normal Uric Acid",
  )

  df["age_group"] = (
      pd.cut(
          df["age_years"],
          bins=[17, 39, 59, 120],
          labels=["18–39 yrs", "40–59 yrs", "60+ yrs"],
      )
      .astype(str)
  )

  return df


# ---------------------------------------------------------------------------
# 3. STAGE PATHOLOGY METADATA & FULL-ORGAN .JPG IMAGE RENDERER
# ---------------------------------------------------------------------------
def resolve_stage_image(filename: str | None) -> str | None:
  if not filename:
    return None
  primary = IMG_DIR / filename
  if primary.exists():
    return str(primary)
  stem = Path(filename).stem
  for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
    candidate = IMG_DIR / f"{stem}{ext}"
    if candidate.exists():
      return str(candidate)
  return None


@st.cache_data
def encode_image_base64(img_path: str) -> tuple[str, str]:
  ext = Path(img_path).suffix.lower().lstrip(".")
  mime = "jpeg" if ext in ["jpg", "jpeg"] else ext
  with open(img_path, "rb") as f:
    b64_data = base64.b64encode(f.read()).decode("utf-8")
  return mime, b64_data


def render_full_width_kidney_image(img_path: str, height_px: int = 385) -> None:
  """Displays the complete kidney from top to bottom while filling the box width seamlessly."""
  mime, b64_data = encode_image_base64(img_path)
  st.markdown(
      f"""
        <div class="kidney-stage-box" style="width:100%; height:{height_px}px; overflow:hidden; border-radius:8px; border:1px solid #CBD5E1; background:#2374AB; display:flex; align-items:center; justify-content:center;">
            <img src="data:image/{mime};base64,{b64_data}"
                 style="width:100%; height:100%; object-fit:contain; object-position:center; display:block;" />
        </div>
        """,
      unsafe_allow_html=True,
  )


STAGE_METADATA = {
    "Normal (No Damage)": {
        "title": "Normal: Healthy Kidney Anatomy",
        "egfr": "eGFR ≥ 90 mL/min/1.73m² & uACR < 30 mg/g",
        "badge": "#10B981",
        "file": "kidney_normal.jpg",
        "pathology": (
            "Healthy kidney tissue: plump, deep red-brown, well-perfused with"
            " natural vessels and no scarring or cortical thinning."
        ),
    },
    "All CKD Stages": {
        "title": "All CKD Stages: All Confirmed CKD Stages (G1–G5)",
        "egfr": "eGFR < 60 or uACR ≥ 30 mg/g (All CKD Stages)",
        "badge": "#0077FF",
        "file": None,
        "pathology": (
            "Combined cohort of all lab-confirmed CKD respondents across Stages"
            " 1–5, capturing early albuminuria and reduced glomerular"
            " filtration."
        ),
    },
    "CKD Stage 1": {
        "title": "CKD Stage 1: Kidney Damage with Normal GFR",
        "egfr": "eGFR ≥ 90 mL/min/1.73m² + uACR ≥ 30 mg/g",
        "badge": "#10B981",
        "file": "kidney_stage1.jpg",
        "pathology": (
            "Mild damage (G1) with preserved filtration rate. Confirmed by"
            " elevated urine albumin-to-creatinine ratio (uACR ≥ 30 mg/g) while"
            " gross anatomy looks nearly normal."
        ),
    },
    "CKD Stage 2": {
        "title": "CKD Stage 2: Mild Reduction in Function",
        "egfr": "eGFR 60–89 mL/min/1.73m² + uACR ≥ 30 mg/g",
        "badge": "#0077FF",
        "file": "kidney_stage2.jpg",
        "pathology": (
            "Mild CKD (G2) confirmed by uACR ≥ 30 mg/g. Early cellular and"
            " microvascular changes appear in the parenchyma, before major"
            " scarring or shrinkage develops."
        ),
    },
    "CKD Stage 3": {
        "title": "CKD Stage 3: Moderate Loss of Function",
        "egfr": "eGFR 30–59 mL/min/1.73m² (Any uACR)",
        "badge": "#F59E0B",
        "file": "kidney_stage3.jpg",
        "pathology": (
            "Moderate loss of function. Visible cortical thinning and paler hue"
            " with moderate fibrous scarring streaks on dissection."
        ),
    },
    "CKD Stage 4": {
        "title": "CKD Stage 4: Severe Loss of Function",
        "egfr": "eGFR 15–29 mL/min/1.73m² (Any uACR)",
        "badge": "#EF4444",
        "file": "kidney_stage4.jpg",
        "pathology": (
            "Severe CKD (G4). Markedly shrunken and atrophied kidney with heavy"
            " granular scarring, pale fibrous cortex, and distorted pyramids."
        ),
    },
    "CKD Stage 5": {
        "title": "CKD Stage 5: Kidney Failure (End-Stage)",
        "egfr": "eGFR < 15 mL/min/1.73m² (Any uACR)",
        "badge": "#9F1239",
        "file": "kidney_stage5.jpg",
        "pathology": (
            "End-stage kidney failure (G5). Profoundly shrunken, extensively"
            " scarred, bumpy kidney where fibrous scar tissue replaces normal"
            " parenchyma."
        ),
    },
}


# ---------------------------------------------------------------------------
# 4. COMPACT SINGLE-VARIABLE & CRISP BINARY RISK CHARTS
# ---------------------------------------------------------------------------
def build_clean_single_var_bar(
    df_sub: pd.DataFrame,
    col: str,
    category_order: list | None = None,
    healthy_mode: bool = False,
) -> go.Figure:
  valid = df_sub[[col, "ckd_status"]].dropna()
  records = []
  groups = (
      category_order
      if category_order
      else sorted(valid[col].unique().tolist(), key=str)
  )
  total_healthy_cohort = len(valid)

  for cat_val in groups:
    grp = valid[valid[col] == cat_val]
    total = len(grp)
    if total == 0:
      continue
    if healthy_mode:
      pct = (
          (total / total_healthy_cohort) * 100
          if total_healthy_cohort > 0
          else 0
      )
      hover_txt = (
          f"{pct:.1f}% ({total:,} of {total_healthy_cohort:,} healthy adults)"
      )
    else:
      ckd_n = (grp["ckd_status"] == "CKD").sum()
      pct = (ckd_n / total) * 100
      hover_txt = f"{pct:.1f}% ({ckd_n:,} of {total:,} adults)"

    records.append({
        "Category": str(cat_val),
        "Metric_Pct": pct,
        "Hover": hover_txt,
    })

  plot_df = pd.DataFrame(records)
  max_val = plot_df["Metric_Pct"].max() if not plot_df.empty else 0
  accent_color = "#10B981" if healthy_mode else "#0077FF"
  colors = [
      accent_color if v == max_val else "#94A3B8" for v in plot_df["Metric_Pct"]
  ]
  x_label = "Healthy Share (%)" if healthy_mode else "CKD Prevalence (%)"

  fig = go.Figure(
      go.Bar(
          x=plot_df["Metric_Pct"],
          y=plot_df["Category"],
          orientation="h",
          marker_color=colors,
          text=plot_df["Metric_Pct"].apply(lambda x: f"{x:.1f}%"),
          textposition="outside",
          textfont=dict(size=11, color="#0F172A"),
          customdata=plot_df["Hover"],
          hovertemplate=(
              f"<b>%{{y}}</b><br>{x_label}: %{{customdata}}<extra></extra>"
          ),
          cliponaxis=False,
      )
  )
  fig.update_layout(
      height=148,
      margin=dict(l=4, r=40, t=4, b=18),
      xaxis_title=x_label,
      xaxis_title_font=dict(size=10.5, color="#0F172A"),
      yaxis_title="",
      showlegend=False,
      plot_bgcolor="white",
      paper_bgcolor="white",
      xaxis=dict(
          gridcolor="#F1F5F9",
          range=[0, max(max_val * 1.28, 12)],
          tickfont=dict(size=10, color="#0F172A"),
      ),
      yaxis=dict(autorange="reversed", tickfont=dict(size=11, color="#0F172A")),
  )
  return fig


def build_binary_risk_comparison(
    df_sub: pd.DataFrame,
    binary_map: dict,
    healthy_mode: bool = False,
) -> go.Figure:
  records = []
  for col, label in binary_map.items():
    if col not in df_sub.columns:
      continue
    valid = df_sub[[col, "ckd_status"]].dropna()
    total_valid = len(valid)
    for status in ["No", "Yes"]:
      grp = valid[valid[col] == status]
      if len(grp) > 0:
        if healthy_mode:
          pct = (len(grp) / total_valid) * 100
          detail = f"{pct:.1f}% ({len(grp):,}/{total_valid:,} healthy adults)"
        else:
          pct = (grp["ckd_status"] == "CKD").mean() * 100
          detail = (
              f"{pct:.1f}% ({(grp['ckd_status']=='CKD').sum()}/{len(grp)})"
          )
        records.append({
            "Risk_Factor": label,
            "Status": "Yes" if status == "Yes" else "No",
            "Metric_Pct": pct,
            "Detail": detail,
        })

  plot_df = pd.DataFrame(records)
  if plot_df.empty:
    return go.Figure()

  yes_color = "#10B981" if healthy_mode else "#0077FF"
  x_label = "Healthy Share (%)" if healthy_mode else "CKD Prevalence (%)"

  fig = px.bar(
      plot_df,
      x="Metric_Pct",
      y="Risk_Factor",
      color="Status",
      barmode="group",
      orientation="h",
      text="Metric_Pct",
      color_discrete_map={
          "No": "#CBD5E1",
          "Yes": yes_color,
      },
      custom_data=["Detail"],
  )
  fig.update_traces(
      texttemplate="%{text:.1f}%",
      textposition="outside",
      textfont=dict(size=11.5, color="#0F172A"),
      hovertemplate=(
          "<b>%{y}</b> (Risk: %{fullData.name})<br>%{customdata[0]}<extra></extra>"
      ),
      cliponaxis=False,
  )
  fig.update_layout(
      height=225,
      margin=dict(l=4, r=44, t=6, b=20),
      xaxis_title=x_label,
      xaxis_title_font=dict(size=10.5, color="#0F172A"),
      yaxis_title="",
      legend_title="",
      legend=dict(
          orientation="h",
          yanchor="bottom",
          y=1.01,
          xanchor="right",
          x=1,
          font=dict(size=10.5, color="#0F172A"),
      ),
      plot_bgcolor="white",
      paper_bgcolor="white",
      xaxis=dict(
          gridcolor="#F1F5F9",
          range=[0, max(plot_df["Metric_Pct"].max() * 1.24, 15)],
          tickfont=dict(size=10, color="#0F172A"),
      ),
      yaxis=dict(tickfont=dict(size=11.5, color="#0F172A")),
  )
  return fig


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
  candidates = (
      [
          "C:/Windows/Fonts/arialbd.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
      ]
      if bold
      else [
          "C:/Windows/Fonts/arial.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
      ]
  )
  for font_path in candidates:
    if Path(font_path).exists():
      return ImageFont.truetype(font_path, size=size)
  return ImageFont.load_default()


def _fit_image_into_box(
    img: Image.Image, box_w: int, box_h: int, bg_color: tuple[int, int, int]
) -> Image.Image:
  canvas = Image.new("RGB", (box_w, box_h), bg_color)
  fitted = img.convert("RGB").copy()
  fitted.thumbnail((box_w - 16, box_h - 16), Image.Resampling.LANCZOS)
  x_off = (box_w - fitted.width) // 2
  y_off = (box_h - fitted.height) // 2
  canvas.paste(fitted, (x_off, y_off))
  return canvas


def build_prevalence_sheet_png(
    stage_name: str,
    spec_dict: dict,
    img_path_str: str | None,
    charts: list[tuple[str, go.Figure]],
    kpi_cards: list[dict] | None = None,
    show_image: bool = True,
) -> tuple[bytes, bool]:
  """Compose top KPI strip + 3-column layout (charts left, kidney center, charts right)."""
  canvas_w, canvas_h = 1920, 1080
  bg_main = (248, 250, 252)
  card_bg = (255, 255, 255)
  border_col = (203, 213, 225)
  text_dark = (15, 23, 42)
  text_muted = (71, 85, 105)

  sheet = Image.new("RGB", (canvas_w, canvas_h), bg_main)
  draw = ImageDraw.Draw(sheet)

  font_title = _load_pil_font(26, bold=True)
  font_sub = _load_pil_font(15, bold=False)
  font_card_title = _load_pil_font(17, bold=True)
  font_kpi_lbl = _load_pil_font(13, bold=True)
  font_kpi_val = _load_pil_font(28, bold=True)
  font_kpi_sub = _load_pil_font(13, bold=False)
  font_body = _load_pil_font(15, bold=False)

  # 1. Header strip
  draw.text(
      (28, 14),
      f"Silent CKD Clinical Explorer — {stage_name}",
      fill=text_dark,
      font=font_title,
  )
  draw.text(
      (28, 46),
      f"{spec_dict['title']}  |  {spec_dict['egfr']}",
      fill=text_muted,
      font=font_sub,
  )

  # 2. Top KPI / Unawareness Strip
  kpi_y = 74
  kpi_h = 92
  cards = kpi_cards or []
  if cards:
    gap = 14
    total_w = canvas_w - 56
    card_w = (total_w - gap * (len(cards) - 1)) // len(cards)
    for i, k in enumerate(cards):
      kx = 28 + i * (card_w + gap)
      accent = tuple(
          int(k.get("accent_rgb", (0, 119, 255))[c]) for c in range(3)
      )
      draw.rectangle(
          [kx, kpi_y, kx + card_w, kpi_y + kpi_h],
          fill=card_bg,
          outline=border_col,
          width=2,
      )
      draw.rectangle([kx, kpi_y, kx + 6, kpi_y + kpi_h], fill=accent)
      draw.text(
          (kx + 16, kpi_y + 8),
          str(k.get("label", "")),
          fill=text_muted,
          font=font_kpi_lbl,
      )
      draw.text(
          (kx + 16, kpi_y + 28),
          str(k.get("value", "")),
          fill=text_dark,
          font=font_kpi_val,
      )
      draw.text(
          (kx + 16, kpi_y + 66),
          str(k.get("sub", "")),
          fill=accent,
          font=font_kpi_sub,
      )
    body_y = kpi_y + kpi_h + 14
  else:
    body_y = 84

  # 3. Three-column body: Left (2 charts) | Center (Kidney + Pathology or Summary) | Right (2 charts)
  body_h = canvas_h - body_y - 24
  col_gap = 16
  usable_w = canvas_w - 56 - 2 * col_gap
  left_w = int(usable_w * 0.34)
  center_w = int(usable_w * 0.30)
  right_w = usable_w - left_w - center_w

  left_x = 28
  center_x = left_x + left_w + col_gap
  right_x = center_x + center_w + col_gap
  chart_card_h = (body_h - 14) // 2

  kaleido_available = True

  def _draw_chart_card(
      cx: int, cy: int, cw: int, ch: int, title: str, fig: go.Figure
  ) -> None:
    nonlocal kaleido_available
    draw.rectangle(
        [cx, cy, cx + cw, cy + ch],
        fill=card_bg,
        outline=border_col,
        width=2,
    )
    draw.text((cx + 14, cy + 10), title, fill=text_dark, font=font_card_title)

    box_w = cw - 24
    box_h = ch - 44
    if kaleido_available:
      try:
        export_fig = go.Figure(fig)
        export_fig.update_layout(
            width=box_w,
            height=box_h,
            margin=dict(l=115, r=36, t=12, b=28),
        )
        png_bytes = export_fig.to_image(format="png", scale=1.5)
        with Image.open(io.BytesIO(png_bytes)) as c_img:
          fitted = _fit_image_into_box(c_img, box_w, box_h, card_bg)
        sheet.paste(fitted, (cx + 12, cy + 36))
      except Exception:
        kaleido_available = False

    if not kaleido_available:
      draw.text(
          (cx + 16, cy + 50),
          "Install 'kaleido==0.2.1' to embed chart graphics in PNG export.",
          fill=text_muted,
          font=font_body,
      )

  # Left column charts (indices 0 and 1)
  if len(charts) > 0:
    _draw_chart_card(
        left_x, body_y, left_w, chart_card_h, charts[0][0], charts[0][1]
    )
  if len(charts) > 1:
    _draw_chart_card(
        left_x,
        body_y + chart_card_h + 14,
        left_w,
        chart_card_h,
        charts[1][0],
        charts[1][1],
    )

  # Center column
  draw.rectangle(
      [center_x, body_y, center_x + center_w, body_y + body_h],
      fill=card_bg,
      outline=border_col,
      width=2,
  )

  words = spec_dict["pathology"].split()
  lines: list[str] = []
  current_line = ""
  max_chars = max(32, (center_w - 36) // 9)
  for word in words:
    test_line = f"{current_line} {word}".strip()
    if len(test_line) <= max_chars:
      current_line = test_line
    else:
      lines.append(current_line)
      current_line = word
  if current_line:
    lines.append(current_line)

  if show_image:
    draw.text(
        (center_x + 14, body_y + 10),
        "Kidney Anatomy & Pathology",
        fill=text_dark,
        font=font_card_title,
    )
    img_box_w = center_w - 28
    img_box_h = int(body_h * 0.58)
    if img_path_str and Path(img_path_str).exists():
      with Image.open(img_path_str) as raw_img:
        kidney_box = _fit_image_into_box(
            raw_img, img_box_w, img_box_h, (35, 116, 171)
        )
    else:
      kidney_box = Image.new("RGB", (img_box_w, img_box_h), (226, 232, 240))
      k_draw = ImageDraw.Draw(kidney_box)
      k_draw.text(
          (20, 20), "Kidney image unavailable", fill=text_muted, font=font_body
      )
    sheet.paste(kidney_box, (center_x + 14, body_y + 38))

    note_y = body_y + 38 + img_box_h + 14
    draw.text(
        (center_x + 14, note_y), "Pathology Note:", fill=text_dark, font=font_body
    )
    ly = note_y + 22
    for ln in lines[:8]:
      draw.text((center_x + 14, ly), ln, fill=text_dark, font=font_body)
      ly += 21
  else:
    draw.text(
        (center_x + 14, body_y + 10),
        "All CKD Stages Summary",
        fill=text_dark,
        font=font_card_title,
    )
    ly = body_y + 48
    for ln in lines[:10]:
      draw.text((center_x + 14, ly), ln, fill=text_dark, font=font_body)
      ly += 22

  # Right column charts (indices 2 and 3)
  if len(charts) > 2:
    _draw_chart_card(
        right_x, body_y, right_w, chart_card_h, charts[2][0], charts[2][1]
    )
  if len(charts) > 3:
    _draw_chart_card(
        right_x,
        body_y + chart_card_h + 14,
        right_w,
        chart_card_h,
        charts[3][0],
        charts[3][1],
    )

  out_buf = io.BytesIO()
  sheet.save(out_buf, format="PNG", optimize=True)
  return out_buf.getvalue(), kaleido_available


# ---------------------------------------------------------------------------
# 5. MAIN DASHBOARD LAYOUT (SINGLE-SCREEN LAPTOP + MOBILE RESPONSIVE)
# ---------------------------------------------------------------------------
df = load_data()

st.markdown(
    """
    <div class="dash-header">
        <div class="dash-title">🩺 Silent Chronic Kidney Disease (CKD) Clinical Explorer</div>
        <span class="dash-sub">NHANES 2017–2018 Adult Cohort</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- TOP BAR: VIEW RADIO BUTTONS + DYNAMIC KPI CARDS SIDE-BY-SIDE ---
nav_col, kpi1_col, kpi2_col = st.columns([1.45, 0.90, 1.35], gap="small")

with nav_col:
  st.markdown(
      "<span style='font-size:0.78rem; font-weight:700; color:#334155;'>SELECT CLINICAL ASSESSMENT VIEW</span>",
      unsafe_allow_html=True,
  )
  stage_options = [
      "Normal (No Damage)",
      "All CKD Stages",
      "CKD Stage 1",
      "CKD Stage 2",
      "CKD Stage 3",
      "CKD Stage 4",
      "CKD Stage 5",
  ]
  selected_stage = st.radio(
      "CKD Stage",
      options=stage_options,
      horizontal=True,
      label_visibility="collapsed",
  )

is_healthy_view = selected_stage == "Normal (No Damage)"
is_all_ckd_view = selected_stage == "All CKD Stages"

if is_healthy_view:
  filtered_df = df[df["ckd_status"] == "No CKD"].copy()
elif is_all_ckd_view:
  filtered_df = df.copy()
else:
  filtered_df = df[
      (df["ckd_status"] == "No CKD") | (df["ckd_stage_label"] == selected_stage)
  ].copy()

total_adults = len(df)
total_ckd_lab = len(df[df["ckd_status"] == "CKD"])

if is_healthy_view:
  healthy_df = df[df["ckd_status"] == "No CKD"]
  total_healthy = len(healthy_df)
  healthy_pct = (total_healthy / total_adults * 100) if total_adults > 0 else 0.0

  valid_bp = healthy_df["bp_category"].dropna()
  normal_bp_n = (valid_bp == "Normal BP (<130/80)").sum()
  normal_bp_pct = (
      (normal_bp_n / len(valid_bp) * 100) if len(valid_bp) > 0 else 0.0
  )

  valid_hba1c = healthy_df[healthy_df["hba1c_category"].notna()][
      "hba1c_category"
  ]
  normal_hba1c_n = (valid_hba1c == "Normal (<5.7%)").sum()
  normal_hba1c_pct = (
      (normal_hba1c_n / len(valid_hba1c) * 100) if len(valid_hba1c) > 0 else 0.0
  )

  valid_ua = healthy_df["uric_acid_category"].dropna()
  normal_ua_n = (valid_ua == "Normal Uric Acid").sum()
  normal_ua_pct = (
      (normal_ua_n / len(valid_ua) * 100) if len(valid_ua) > 0 else 0.0
  )

  with kpi1_col:
    st.markdown(
        f"""
            <div class="kpi-card-healthy">
                <div class="kpi-title">Healthy Respondents (No CKD)</div>
                <div class="kpi-value">{total_healthy:,}</div>
                <div class="kpi-sub" style="color:#059669;">{healthy_pct:.1f}% of cohort ({total_adults:,} total adults)</div>
            </div>
            """,
        unsafe_allow_html=True,
    )

  with kpi2_col:
    st.markdown(
        f"""
            <div class="tri-kpi-grid">
                <div class="mini-kpi-healthy">
                    <div class="mini-kpi-title">Normal BP (&lt;130/80)</div>
                    <div class="mini-kpi-value">{normal_bp_pct:.1f}%</div>
                    <div class="mini-kpi-sub">{normal_bp_n:,} of {len(valid_bp):,}</div>
                </div>
                <div class="mini-kpi-healthy">
                    <div class="mini-kpi-title">Normal HbA1c (&lt;5.7%)</div>
                    <div class="mini-kpi-value">{normal_hba1c_pct:.1f}%</div>
                    <div class="mini-kpi-sub">{normal_hba1c_n:,} of {len(valid_hba1c):,}</div>
                </div>
                <div class="mini-kpi-healthy">
                    <div class="mini-kpi-title">Normal Uric Acid</div>
                    <div class="mini-kpi-value">{normal_ua_pct:.1f}%</div>
                    <div class="mini-kpi-sub">{normal_ua_n:,} of {len(valid_ua):,}</div>
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )
else:
  if is_all_ckd_view:
    stage_df = df[df["ckd_status"] == "CKD"]
    stage_n = len(stage_df)
    stage_share_of_ckd = 100.0 if total_ckd_lab > 0 else 0.0
    stage_share_of_cohort = (
        (stage_n / total_adults * 100) if total_adults > 0 else 0.0
    )
    kpi1_title = "All CKD Stages Respondents (Lab)"
    kpi1_sub = f"100.0% of CKD cases ({stage_share_of_cohort:.1f}% of {total_adults:,} adults)"
  else:
    stage_df = df[df["ckd_stage_label"] == selected_stage]
    stage_n = len(stage_df)
    stage_share_of_ckd = (
        (stage_n / total_ckd_lab * 100) if total_ckd_lab > 0 else 0.0
    )
    stage_share_of_cohort = (
        (stage_n / total_adults * 100) if total_adults > 0 else 0.0
    )
    kpi1_title = f"{selected_stage} Respondents from Lab"
    kpi1_sub = f"{stage_share_of_ckd:.1f}% of {total_ckd_lab:,} CKD cases ({stage_share_of_cohort:.1f}% of cohort)"

  if "told_failing_kidneys" in stage_df.columns and stage_n > 0:
    stage_undiagnosed_n = (stage_df["told_failing_kidneys"] == "No").sum()
    stage_undiagnosed_pct = (stage_undiagnosed_n / stage_n) * 100
  else:
    stage_undiagnosed_n = 0
    stage_undiagnosed_pct = 0.0

  with kpi1_col:
    st.markdown(
        f"""
            <div class="kpi-card">
                <div class="kpi-title">{kpi1_title}</div>
                <div class="kpi-value">{stage_n:,}</div>
                <div class="kpi-sub">{kpi1_sub}</div>
            </div>
            """,
        unsafe_allow_html=True,
    )

  with kpi2_col:
    st.markdown(
        f"""
            <div class="kpi-card" style="border-left-color:#EF4444;">
                <div class="kpi-title">% Undiagnosed in {selected_stage}</div>
                <div class="kpi-value">{stage_undiagnosed_pct:.1f}%</div>
                <div class="kpi-sub" style="color:#DC2626;">{stage_undiagnosed_n:,} of {stage_n:,} unaware of kidney disease</div>
            </div>
            """,
        unsafe_allow_html=True,
    )

# --- PLAIN-LANGUAGE READING GUIDE BANNER + EXPANDABLE GUIDE ---
guide_col, help_col = st.columns([3.2, 1.0], gap="small")

with guide_col:
  if is_healthy_view:
    st.markdown(
        """
            <div class="plain-guide-healthy">
                <strong>💡 How to read these charts:</strong> You are viewing <strong>healthy adults without kidney disease</strong> (eGFR ≥ 60 &amp; uACR &lt; 30 mg/g). Each green bar shows how that healthy population is distributed across age, lifestyle, and health traits.
            </div>
            """,
        unsafe_allow_html=True,
    )
  elif is_all_ckd_view:
    st.markdown(
        """
            <div class="plain-guide">
                <strong>💡 How to read All CKD Stages charts:</strong> Each bar shows <strong>how common lab-confirmed CKD (Stages 1–5 combined) is within that group</strong> compared to healthy adults. <strong>Longer blue bars = higher CKD prevalence</strong> in that group.
            </div>
            """,
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        f"""
            <div class="plain-guide">
                <strong>💡 How to read {selected_stage} charts:</strong> Each bar shows <strong>how common {selected_stage} is within that specific group</strong> compared to healthy adults. <strong>Longer blue bars = higher risk</strong> for that group (hover over any bar to see exact counts).
            </div>
            """,
        unsafe_allow_html=True,
    )

with help_col:
  with st.expander("ℹ️ Quick Guide for Non-Stats Viewers", expanded=False):
    st.markdown(
        """
- **How CKD Stages Are Defined:** CKD is identified using both **blood filtration rate (eGFR)** and **urine protein leakage (uACR ≥ 30 mg/g)**. Stages 1 and 2 have normal/mildly reduced eGFR but confirmed kidney damage via elevated uACR; Stages 3–5 reflect moderate-to-severe drops in eGFR.
- **All CKD Stages View (Blue):** Groups all lab-confirmed CKD adults (Stages 1–5) together so you can see total CKD burden and undiagnosed share across the cohort.
- **Normal View (Green):** Shows healthy adults with normal filtration (`eGFR ≥ 60`) and no protein leakage (`uACR < 30 mg/g`).
- **CKD Stage 1–5 Views (Blue):** Compares adults in that CKD stage against healthy adults.
- **Yes vs. No Bars:** In *Clinical Risk Factors*, compare the **Blue (Yes)** bar against the **Gray (No)** bar. A bigger gap means stronger risk.
- **Why "% Undiagnosed" Matters:** Many people with early CKD feel completely fine and do not know their kidneys are affected until routine vitals or lab tests catch it.
            """
    )

# --- 3-COLUMN PREVALENCE & ANATOMY GRID ---
col_left, col_center, col_right = st.columns([1.15, 0.90, 1.25], gap="small")
metric_prefix = "Healthy Share" if is_healthy_view else f"{selected_stage}"

# LEFT COLUMN
with col_left:
  with st.container(border=True):
    st.markdown(
        f'<div class="card-title">{metric_prefix} • Demographics & Lifestyle</div>',
        unsafe_allow_html=True,
    )
    demo_var = st.radio(
        "Demographic variable",
        options=["Age Group", "Gender", "Smoking Status"],
        horizontal=True,
        label_visibility="collapsed",
        key="demo_radio",
    )
    demo_map = {
        "Age Group": ("age_group", ["18–39 yrs", "40–59 yrs", "60+ yrs"]),
        "Gender": ("gender", ["Female", "Male"]),
        "Smoking Status": ("smoking_status", ["Never", "Former", "Current"]),
    }
    col_key, cat_ord = demo_map[demo_var]
    fig_demo = build_clean_single_var_bar(
        filtered_df, col_key, cat_ord, healthy_mode=is_healthy_view
    )
    st.plotly_chart(
        fig_demo,
        width="stretch",
        config={"displayModeBar": False},
    )

  with st.container(border=True):
    st.markdown(
        f'<div class="card-title">{metric_prefix} • Healthcare Utilization</div>',
        unsafe_allow_html=True,
    )
    hc_var = st.radio(
        "Healthcare variable",
        options=["Self-Rated Health", "Hospital Stay (12m)", "Routine Care"],
        horizontal=True,
        label_visibility="collapsed",
        key="hc_radio",
    )
    hc_map = {
        "Self-Rated Health": (
            "general_health_status",
            ["Excellent", "Very Good", "Good", "Fair", "Poor"],
        ),
        "Hospital Stay (12m)": ("overnight_hospital_stay_12m", ["No", "Yes"]),
        "Routine Care": ("has_routine_care_place", None),
    }
    col_key, cat_ord = hc_map[hc_var]
    fig_hc = build_clean_single_var_bar(
        filtered_df, col_key, cat_ord, healthy_mode=is_healthy_view
    )
    st.plotly_chart(
        fig_hc,
        width="stretch",
        config={"displayModeBar": False},
    )

# RIGHT COLUMN (built before center so all 4 charts are available for PNG sheet export)
with col_right:
  with st.container(border=True):
    st.markdown(
        f'<div class="card-title">{metric_prefix} • Clinical Risk Factors</div>',
        unsafe_allow_html=True,
    )
    fig_rf = build_binary_risk_comparison(
        filtered_df,
        {
            "taking_bp_meds": "Taking BP Meds",
            "diagnosed_hypertension": "Hypertension Dx",
            "has_cvd_history": "CVD History",
            "told_had_diabetes": "Diabetes Dx",
            "had_kidney_stones": "Kidney Stones",
        },
        healthy_mode=is_healthy_view,
    )
    st.plotly_chart(
        fig_rf, width="stretch", config={"displayModeBar": False}
    )

  with st.container(border=True):
    st.markdown(
        f'<div class="card-title">{metric_prefix} • Vital & Lab Results</div>',
        unsafe_allow_html=True,
    )
    lab_var = st.radio(
        "Lab variable",
        options=["Glycemic (HbA1c)", "Blood Pressure", "Serum Uric Acid"],
        horizontal=True,
        label_visibility="collapsed",
        key="lab_radio",
    )
    lab_map = {
        "Glycemic (HbA1c)": (
            "hba1c_category",
            ["Normal (<5.7%)", "Prediabetes (5.7–6.4%)", "Diabetes (≥6.5%)"],
        ),
        "Blood Pressure": (
            "bp_category",
            ["Normal BP (<130/80)", "Elevated BP (≥130/80)"],
        ),
        "Serum Uric Acid": (
            "uric_acid_category",
            ["Normal Uric Acid", "High Uric Acid"],
        ),
    }
    col_key, cat_ord = lab_map[lab_var]
    fig_lab = build_clean_single_var_bar(
        filtered_df, col_key, cat_ord, healthy_mode=is_healthy_view
    )
    st.plotly_chart(
        fig_lab,
        width="stretch",
        config={"displayModeBar": False},
    )

# CENTER COLUMN: Full-Organ Anatomical Kidney Image (hidden for All CKD Stages) + Pathology Note + Slide PNG Download
with col_center:
  with st.container(border=True):
    spec = STAGE_METADATA[selected_stage]
    st.markdown(
        f"""
            <div style="text-align:center;">
                <span style="background:{spec['badge']}18; color:{spec['badge']}; font-weight:700; font-size:0.74rem; padding:3px 10px; border-radius:999px;">
                    {spec['egfr']}
                </span>
                <div style="font-size:0.98rem; font-weight:800; color:#0F172A; margin:5px 0 6px 0;">
                    {spec['title']}
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )

    show_center_image = not is_all_ckd_view
    img_path = resolve_stage_image(spec["file"]) if show_center_image else None

    if show_center_image:
      if img_path:
        render_full_width_kidney_image(img_path, height_px=385)
      else:
        st.warning(f"Image not found at `{IMG_DIR / spec['file']}`")
        uploaded_img = st.file_uploader(
            f"Upload image for {selected_stage}",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"uploader_{selected_stage}",
            label_visibility="collapsed",
        )
        if uploaded_img is not None:
          IMG_DIR.mkdir(parents=True, exist_ok=True)
          with open(IMG_DIR / spec["file"], "wb") as f:
            f.write(uploaded_img.getbuffer())
          st.rerun()

    st.markdown(
        f"""
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:8px 10px; margin-top:8px; font-size:0.80rem; color:#0F172A; text-align:left; line-height:1.4;">
                <strong>Pathology Note:</strong> {spec['pathology']}
            </div>
            """,
        unsafe_allow_html=True,
    )

    if is_healthy_view:
      slide_kpis = [
          {
              "label": "HEALTHY RESPONDENTS (NO CKD)",
              "value": f"{total_healthy:,}",
              "sub": f"{healthy_pct:.1f}% of cohort ({total_adults:,} total adults)",
              "accent_rgb": (16, 185, 129),
          },
          {
              "label": "NORMAL BASELINES (BP / HBA1C / URIC ACID)",
              "value": f"{normal_bp_pct:.1f}% / {normal_hba1c_pct:.1f}% / {normal_ua_pct:.1f}%",
              "sub": "Healthy reference share across key labs",
              "accent_rgb": (5, 150, 105),
          },
      ]
    else:
      slide_kpis = [
          {
              "label": kpi1_title.upper(),
              "value": f"{stage_n:,}",
              "sub": kpi1_sub,
              "accent_rgb": (0, 119, 255),
          },
          {
              "label": f"% UNDIAGNOSED IN {selected_stage.upper()}",
              "value": f"{stage_undiagnosed_pct:.1f}%",
              "sub": f"{stage_undiagnosed_n:,} of {stage_n:,} unaware of kidney disease",
              "accent_rgb": (239, 68, 68),
          },
      ]

    sheet_png_bytes, kaleido_ok = build_prevalence_sheet_png(
        stage_name=selected_stage,
        spec_dict=spec,
        img_path_str=img_path,
        charts=[
            (f"{metric_prefix} • {demo_var}", fig_demo),
            (f"{metric_prefix} • {hc_var}", fig_hc),
            (f"{metric_prefix} • Clinical Risk Factors", fig_rf),
            (f"{metric_prefix} • {lab_var}", fig_lab),
        ],
        kpi_cards=slide_kpis,
        show_image=show_center_image,
    )
    safe_slug = (
        selected_stage.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )
    st.download_button(
        label=f"Download {selected_stage} Slide (.png)",
        data=sheet_png_bytes,
        file_name=f"ckd_slide_{safe_slug}.png",
        mime="image/png",
        width="stretch",
    )
    if not kaleido_ok:
      st.caption(
          "Tip: Install `kaleido==0.2.1` so chart bars render inside the"
          " exported PNG slide."
      )


# ---------------------------------------------------------------------------
# 6. SILENT RISK PROFILE SECTION (BELOW THE FOLD)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "### 🔬 Silent Risk Profile: Undiagnosed CKD vs. Aware CKD & Healthy Controls"
)
st.markdown(
    """
    Many individuals in the early or intermediate stages of chronic kidney disease
    have no outward symptoms and have never been told by a healthcare provider that
    their kidneys are affected. Comparing **Undiagnosed CKD (Silent)** against
    **Diagnosed CKD (Aware)** and **No CKD (Healthy Controls)** highlights how
    hidden cases already carry elevated cardiometabolic and renal risk markers
    such as higher blood pressure, glycemic load (HbA1c), and serum uric acid.
    Because routine primary care visits already capture several of these vitals
    and labs, recognizing silent risk early creates a practical window for
    screening, confirmatory testing, and timely kidney protection.
    """
)
st.caption(
    "Key Takeaway: People with hidden (undiagnosed) CKD already show elevated"
    " blood pressure, blood sugar, and uric acid similar to diagnosed"
    " patients. This means routine clinic checkups can spot silent kidney risk"
    " early."
)

if "told_failing_kidneys" in df.columns:
  df["awareness_group"] = np.select(
      [
          df["ckd_status"] == "No CKD",
          (df["ckd_status"] == "CKD") & (df["told_failing_kidneys"] == "No"),
          (df["ckd_status"] == "CKD") & (df["told_failing_kidneys"] == "Yes"),
      ],
      [
          "No CKD (Healthy Controls)",
          "Undiagnosed CKD (Silent)",
          "Diagnosed CKD (Aware)",
      ],
      default="Unknown",
  )
  profile_df = df[df["awareness_group"] != "Unknown"].copy()

  prof_left, prof_right = st.columns([1.45, 1.0], gap="medium")

  with prof_left:
    with st.container(border=True):
      metric_choice = st.selectbox(
          "Select Clinical Marker to Compare:",
          options=[
              ("age_years", "Age (Years)"),
              ("clean_systolic_bp", "Systolic Blood Pressure (mmHg)"),
              ("glycohemoglobin_hba1c_pct", "Glycohemoglobin HbA1c (%)"),
              ("serum_uric_acid_mg_dl", "Serum Uric Acid (mg/dL)"),
          ],
          format_func=lambda x: x[1],
      )
      col_name, col_label = metric_choice
      fig_box = px.box(
          profile_df,
          x="awareness_group",
          y=col_name,
          color="awareness_group",
          points="outliers",
          labels={"awareness_group": "Group", col_name: col_label},
          color_discrete_map={
              "No CKD (Healthy Controls)": "#10B981",
              "Undiagnosed CKD (Silent)": "#EF4444",
              "Diagnosed CKD (Aware)": "#0077FF",
          },
      )
      fig_box.update_layout(
          height=310,
          margin=dict(l=8, r=12, t=12, b=16),
          showlegend=False,
          plot_bgcolor="white",
          paper_bgcolor="white",
      )
      st.plotly_chart(fig_box, width="stretch")

  with prof_right:
    with st.container(border=True):
      st.markdown("**Awareness Status Among CKD Respondents**")
      ckd_only = profile_df[profile_df["ckd_status"] == "CKD"]
      if not ckd_only.empty:
        aware_counts = (
            ckd_only["awareness_group"]
            .value_counts()
            .reset_index(name="Count")
        )
        aware_counts.columns = ["Group", "Count"]
        aware_counts["Share (%)"] = (
            aware_counts["Count"] / len(ckd_only) * 100
        ).round(1)
        fig_donut = px.pie(
            aware_counts,
            names="Group",
            values="Count",
            hole=0.45,
            color="Group",
            color_discrete_map={
                "No CKD (Healthy Controls)": "#10B981",
                "Undiagnosed CKD (Silent)": "#EF4444",
                "Diagnosed CKD (Aware)": "#0077FF",
            },
        )
        fig_donut.update_layout(
            height=220,
            margin=dict(l=6, r=6, t=10, b=10),
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig_donut, width="stretch")
        st.dataframe(aware_counts, width="stretch", hide_index=True)