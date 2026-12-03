"""Constants taken from the lab notebook (random_state=42)."""

RANDOM_STATE = 42
ALERT_FRACTION = 0.01

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLS = ["Time"] + V_COLS + ["Amount"]
ENGINEERED_COLS = ["Log_Amount", "Hour_sin", "Hour_cos", "Is_Zero_Amount", "V_L2_Norm"]
MODEL_COLS = V_COLS + ENGINEERED_COLS

# Top 8 V columns by single-feature PR-AUC on val.csv during EDA.
# The forest is still fit without labels.
TOP_V_FEATURES = ["V17", "V14", "V12", "V11", "V10", "V16", "V4", "V3"]

WINNING_ISO = {
    "n_estimators": 200,
    "max_samples": 256,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
