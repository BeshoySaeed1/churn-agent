"""Tool 1: ML churn prediction. Works on its own: python -m tools.ml_tool"""
import joblib
import pandas as pd
from config import MODEL_PATH

# model saved by train_model.py (path is set in config.py)
MODEL_FILE = MODEL_PATH

REQUIRED = ["tenure", "Contract", "MonthlyCharges"]

# same encoding as in the preprocessing script
BINARY_MAPS = {
    "gender": {"Male": 1, "Female": 0},
    "Partner": {"Yes": 1, "No": 0},
    "Dependents": {"Yes": 1, "No": 0},
    "PhoneService": {"Yes": 1, "No": 0},
    "PaperlessBilling": {"Yes": 1, "No": 0},
}
CONTRACT_MAP = {"Month-to-month": 0, "One year": 1, "Two year": 2}
ONEHOT_COLS = {
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}
# every allowed text value, used to check the input
ALLOWED = {k: list(m) for k, m in BINARY_MAPS.items()}
ALLOWED["Contract"] = list(CONTRACT_MAP)
ALLOWED.update(ONEHOT_COLS)
# all input names the tool understands
INPUT_NAMES = (list(ALLOWED) + ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"])

_bundle = None


def predict_churn(features: dict) -> dict:
    """Return churn probability for one customer. Never raises: errors come back as {"error": ...}."""
    global _bundle
    try:
        if not isinstance(features, dict):
            return {"error": "features must be a JSON object"}
        missing = [r for r in REQUIRED if r not in features]
        if missing:
            return {"error": f"missing required features: {missing}", "missing": missing}
        for k, allowed in ALLOWED.items():
            if k in features and features[k] not in allowed:
                return {"error": f"invalid value for {k}: {features[k]!r}. Allowed: {allowed}"}
        try:
            tenure = float(features["tenure"]); monthly = float(features["MonthlyCharges"])
        except (TypeError, ValueError):
            return {"error": "tenure and MonthlyCharges must be numbers"}
        if tenure < 0 or tenure > 100 or monthly <= 0 or monthly > 500:
            return {"error": "out of range: tenure must be 0-100 months, MonthlyCharges 0-500"}

        # load the saved model once
        if _bundle is None:
            _bundle = joblib.load(MODEL_FILE)
        b = _bundle

        # start from the typical customer (already encoded, original units)
        row = dict(b["defaults"])
        assumed = [k for k in INPUT_NAMES if k not in features]

        # numeric inputs
        row["tenure"], row["MonthlyCharges"] = tenure, monthly
        row["TotalCharges"] = float(features["TotalCharges"]) if "TotalCharges" in features else tenure * monthly
        if "SeniorCitizen" in features:
            row["SeniorCitizen"] = int(features["SeniorCitizen"])

        # label encoding (binary columns and Contract)
        for col, mapping in BINARY_MAPS.items():
            if col in features:
                row[col] = mapping[features[col]]
        row["Contract"] = CONTRACT_MAP[features["Contract"]]

        # one-hot encoding: reset the column's dummies, then switch on the given value
        for col in ONEHOT_COLS:
            if col in features:
                for f in b["features"]:
                    if f.startswith(col + "_"):
                        row[f] = 0
                dummy = f"{col}_{features[col]}"
                if dummy in b["features"]:  # first value (drop_first) stays all zeros
                    row[dummy] = 1

        # same column order as training, then the same scaling
        X = pd.DataFrame([row])[b["features"]]
        X[b["scale_cols"]] = b["scaler"].transform(X[b["scale_cols"]])

        p = float(b["model"].predict_proba(X)[0, 1])
        return {"churn_probability": round(p, 3),
                "prediction": "likely to churn" if p >= 0.5 else "unlikely to churn",
                "risk_level": "high" if p >= 0.6 else "medium" if p >= 0.35 else "low",
                "assumed_default_features": assumed,
                "model_metrics": b["metrics"]}
    except FileNotFoundError:
        return {"error": "model file not found. Run the preprocessing and train_model scripts first"}
    except Exception as e:  # tool errors must not crash the agent
        return {"error": f"ml tool failed: {type(e).__name__}: {e}"}


if __name__ == "__main__":
    print(predict_churn({"tenure": 2, "Contract": "Month-to-month", "MonthlyCharges": 85.0,
                         "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}))
    print(predict_churn({"tenure": 60, "Contract": "Two year", "MonthlyCharges": 40.0}))
