from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Employee Attrition Risk Simulator",
    layout="wide",
)

ARTIFACT_PATH = Path("artifacts/logistic_regression_pruned.joblib")
DEFAULT_THRESHOLD = 0.69


@st.cache_resource
def load_artifact(path: Path = ARTIFACT_PATH) -> dict | None:
    if not path.exists():
        return None
    loaded = joblib.load(path)
    if isinstance(loaded, dict) and "pipeline" in loaded:
        return loaded
    return {"pipeline": loaded, "threshold": DEFAULT_THRESHOLD}


def add_band_ratio(df_in: pd.DataFrame, band_ref: pd.DataFrame | None, global_med: float | None) -> pd.DataFrame:
    out = df_in.copy()
    if "fold_income_to_band_med" in out.columns:
        return out

    needed = {"job_role", "job_level", "monthly_income"}
    if needed.issubset(out.columns) and band_ref is not None:
        ref = band_ref.copy()
        ref.columns = [str(c).strip().lower().replace(" ", "_") for c in ref.columns]
        join_cols = [c for c in ["job_role", "job_level"] if c in ref.columns]
        med_col = "_band_med" if "_band_med" in ref.columns else [c for c in ref.columns if c not in join_cols][-1]

        if len(join_cols) == 2:
            merged = out.merge(ref[join_cols + [med_col]], on=join_cols, how="left")
            denom = (
                merged[med_col]
                .fillna(global_med if global_med is not None else out["monthly_income"].median())
                .to_numpy(dtype=float)
            )
            out["fold_income_to_band_med"] = out["monthly_income"].to_numpy(dtype=float) / np.where(denom == 0, 1.0, denom)
    return out


def prepare_row(inputs: dict, bundle: dict) -> pd.DataFrame:
    defaults = bundle.get("defaults", {})
    row = {**defaults, **inputs}
    df_row = pd.DataFrame([row])

    df_row = add_band_ratio(
        df_row,
        band_ref=bundle.get("band_ref"),
        global_med=bundle.get("global_med"),
    )

    cols = bundle.get("feature_columns")
    if cols:
        for missing in set(cols) - set(df_row.columns):
            df_row[missing] = defaults.get(missing, 0)
        df_row = df_row[cols]
    return df_row


def get_top_drivers(df_row: pd.DataFrame, pipe, top_n: int = 6) -> pd.DataFrame:
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    x_vec = prep.transform(df_row)[0]
    num_cols = list(prep.transformers_[0][2])
    cat_cols = list(prep.transformers_[1][2])
    ohe = prep.named_transformers_["cat"].named_steps["ohe"]
    ohe_cols = list(ohe.get_feature_names_out(cat_cols))
    feat_names = num_cols + ohe_cols

    impacts = x_vec * clf.coef_[0]
    res = pd.DataFrame({
        "Feature": feat_names,
        "Direction": np.where(impacts >= 0, "Increases Risk", "Reduces Risk"),
        "LogOdds_Impact": np.round(impacts, 4),
        "_abs": np.abs(impacts),
    })
    return res.sort_values("_abs", ascending=False).drop(columns=["_abs"]).head(top_n)


bundle = load_artifact()

st.title("Employee Attrition Risk Simulator")
st.caption("Model: Logistic Regression (Pruned, C=0.25) | Operational Threshold: 0.69")
st.info("Click the arrow icon in the top-left corner to open the **Employee Profile** panel and select role, income, overtime, and marital status.")

if bundle is None:
    st.error(f"Artifact file not found: `{ARTIFACT_PATH}`")
    st.stop()

pipe = bundle["pipeline"]
threshold = float(bundle.get("threshold", DEFAULT_THRESHOLD))
cats = bundle.get("categories", {})

with st.sidebar:
    st.header("Employee Profile")
    st.caption("Adjust role, department, compensation, and work conditions.")
    st.divider()
    job_role = st.selectbox("Job Role", cats.get("job_role", ["Sales Executive", "Laboratory Technician", "Research Director"]))
    department = st.selectbox("Department", cats.get("department", ["Sales", "Research & Development", "Human Resources"]))
    job_level = st.slider("Job Level", 1, 5, 2)
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=30000, value=5000, step=250)
    over_time = st.selectbox("OverTime", cats.get("over_time", ["No", "Yes"]))
    business_travel = st.selectbox("Business Travel", cats.get("business_travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]))
    marital_status = st.selectbox("Marital Status", cats.get("marital_status", ["Single", "Married", "Divorced"]))

c1, c2, c3 = st.columns(3)
with c1:
    age = st.slider("Age", 18, 65, 32)
    total_working_years = st.slider("Total Working Years", 0, 40, 8)
    num_companies_worked = st.slider("Num Companies Worked", 0, 10, 2)
with c2:
    years_at_company = st.slider("Years at Company", 0, 40, 4)
    years_in_current_role = st.slider("Years in Current Role", 0, 20, 2)
    years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
with c3:
    job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
    environment_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
    work_life_balance = st.slider("Work-Life Balance (1-4)", 1, 4, 3)

user_payload = {
    "job_role": job_role,
    "department": department,
    "job_level": job_level,
    "monthly_income": monthly_income,
    "over_time": over_time,
    "business_travel": business_travel,
    "marital_status": marital_status,
    "age": age,
    "total_working_years": total_working_years,
    "num_companies_worked": num_companies_worked,
    "years_at_company": years_at_company,
    "years_in_current_role": years_in_current_role,
    "years_since_last_promotion": years_since_last_promotion,
    "job_satisfaction": job_satisfaction,
    "environment_satisfaction": environment_satisfaction,
    "work_life_balance": work_life_balance,
}

X_single = prepare_row(user_payload, bundle)
prob = float(pipe.predict_proba(X_single)[0, 1])
is_high_risk = prob >= threshold

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Attrition Probability", f"{prob:.1%}")
m2.metric("Threshold", f"{threshold:.0%}")
m3.metric("Risk Status", "High Risk" if is_high_risk else "Low Risk")

if is_high_risk:
    st.error(f"Predicted attrition risk ({prob:.1%}) is at or above the {threshold:.0%} threshold.")
else:
    st.success(f"Predicted attrition risk ({prob:.1%}) is below the {threshold:.0%} threshold.")

st.subheader("Top Drivers for Current Profile")
st.dataframe(get_top_drivers(X_single, pipe), use_container_width=True, hide_index=True)