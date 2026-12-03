# Model training (runs right after the preprocessing script, uses X_train, X_test, y_train, y_test)
import joblib
from pathlib import Path
from config import MODEL_PATH
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

# Training

# default Gradient Boosting model
model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)
print("Train accuracy:", round(model.score(X_train, y_train), 3))

# Cross Validation

# 5 folds, same churn ratio in every fold, scored with roc_auc
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"CV roc_auc: {scores.mean():.3f} +/- {scores.std():.3f}")

# Hyperparameter Tuning

# try 8 combinations with GridSearchCV and keep the best one
param_grid = {
    "n_estimators": [100, 200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [2, 3],
}
search = GridSearchCV(GradientBoostingClassifier(random_state=42), param_grid,
                      cv=cv, scoring="roc_auc", n_jobs=-1)
search.fit(X_train, y_train)
print("Best params:", search.best_params_)
print(f"Best CV roc_auc: {search.best_score_:.3f}")
model = search.best_estimator_

# Evaluation

# predict on the test set (never used in training)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
acc = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, proba)
print(f"Test accuracy={acc:.3f} roc_auc={auc:.3f}")
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))

# Save Model

# typical value of every feature (median), in the original unscaled units
typical = X_train.copy()
typical[scale_cols] = scaler.inverse_transform(typical[scale_cols])
defaults = {c: float(v) for c, v in typical.median().items()}

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump({
    "model": model,
    "scaler": scaler,
    "scale_cols": scale_cols,
    "features": list(X_train.columns),
    "defaults": defaults,
    "metrics": {"accuracy": round(acc, 4), "roc_auc": round(auc, 4),
                "cv_roc_auc": round(float(scores.mean()), 4),
                "best_params": search.best_params_},
}, MODEL_PATH)
print("Saved", MODEL_PATH)
