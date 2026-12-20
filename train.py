"""California house-price prediction with regression models.

This script compares a Linear Regression baseline with Random Forest and
Gradient Boosting models. Its scikit-learn pipelines handle missing values,
create a few useful features, and encode the categorical location field.

Run with:
    python train.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path("data/housing.csv")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)
SEED = 42
TARGET = "median_house_value"


def add_features(df):
    """Add ratios that describe each household instead of the whole district."""
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["people_per_household"] = df["population"] / df["households"]
    return df


def build_preprocessor(numeric_cols, categorical_cols):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", numeric, numeric_cols), ("cat", categorical, categorical_cols)])


def evaluate(name, model, X_train, X_test, y_train, y_test):
    cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    row = {
        "model": name,
        "cv_r2": cv_r2.mean(),
        "train_r2": model.score(X_train, y_train),
        "test_r2": r2_score(y_test, pred),
        "test_mae": mean_absolute_error(y_test, pred),
        "test_rmse": np.sqrt(mean_squared_error(y_test, pred)),
    }
    print(f"{name:20s} CV R2 {row['cv_r2']:.3f} | train R2 {row['train_r2']:.3f} | "
          f"test R2 {row['test_r2']:.3f} | MAE ${row['test_mae']:,.0f} | RMSE ${row['test_rmse']:,.0f}")
    return row, pred


def main():
    df = add_features(pd.read_csv(DATA))
    print(f"Rows: {len(df)}, missing total_bedrooms: {df['total_bedrooms'].isna().sum()}")
    print(f"Share of houses priced at the $500k cap: {(df[TARGET] >= 500000).mean():.1%}\n")

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    categorical_cols = ["ocean_proximity"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=SEED),
    }

    rows, preds = [], {}
    for name, reg in models.items():
        pipe = Pipeline([("prep", build_preprocessor(numeric_cols, categorical_cols)), ("model", reg)])
        row, pred = evaluate(name, pipe, X_train, X_test, y_train, y_test)
        rows.append(row)
        preds[name] = (pipe, pred)

    pd.DataFrame(rows).round(4).to_csv(RESULTS / "model_comparison.csv", index=False)

    # Compare predicted and actual values for the best model.
    best_name = max(rows, key=lambda r: r["test_r2"])["model"]
    best_pipe, best_pred = preds[best_name]
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, best_pred, s=4, alpha=0.3)
    lim = [0, 520000]
    plt.plot(lim, lim, color="red", linewidth=1)
    plt.xlabel("Actual price ($)")
    plt.ylabel("Predicted price ($)")
    plt.title(f"{best_name}: predicted vs actual")
    plt.tight_layout()
    plt.savefig(RESULTS / "predicted_vs_actual.png", dpi=150)
    plt.close()

    # Show the most important features learned by the Random Forest.
    rf_pipe = preds["Random Forest"][0]
    names = rf_pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__")[-1] for n in names]
    imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=names).nlargest(10)
    imp.sort_values().plot(kind="barh")
    plt.title("Top 10 feature importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=150)
    plt.close()
    print(f"\nBest model on test set: {best_name}")
    print(f"Top features: {', '.join(imp.index[:5])}")
    print(f"Saved results to {RESULTS}/")


if __name__ == "__main__":
    main()
