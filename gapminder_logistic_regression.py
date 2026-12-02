"""SDS 307 - Homework 2: Logistic Regression on Real Data.

Author: Nurdaulet Pernebek
Data: historical Gapminder sample (1952-2007), a reproducible Plotly snapshot.
Data portal: https://www.gapminder.org/data/
Snapshot documentation: https://jennybc.github.io/gapminder/reference/gapminder.html
Snapshot access date: 2026-11-24 (NOT a measurement date).
Exact snapshot CSV: https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv

Requirements: pandas, numpy, scikit-learn, matplotlib; plotly only if the
optional CSV is absent. Run: python HW2_Pernebek_Nurdaulet.py
Uses HW2_Gapminder_Data.csv in the same directory when available. Otherwise
regenerates the exact public historical snapshot via plotly.express.
The CSV is a reproducibility aid; Moodle requires only the .py and PDF.
The code generates additional figures and summary CSVs in hw2_outputs/.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent / "hw2_outputs"
ORIGINAL_DATA_PORTAL = "https://www.gapminder.org/data/"
SNAPSHOT_DOCUMENTATION = "https://jennybc.github.io/gapminder/reference/gapminder.html"
EXACT_SNAPSHOT_CSV_URL = "https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv"
DATA_ACCESSED_ON = "2026-11-24"
DATA_CSV = Path(__file__).resolve().parent / "HW2_Gapminder_Data.csv"
SIMPLE_FEATURES = ["year", "log10_gdp_per_capita"]
NUMERIC_FEATURES = ["year", "log10_gdp_per_capita", "log10_population"]
CATEGORICAL_FEATURES = ["continent", "country"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_and_clean():
    """Start from the verified public historical Gapminder snapshot."""
    if DATA_CSV.exists():
        original = pd.read_csv(DATA_CSV)
        data_load_method = "local CSV snapshot"
    else:
        try:
            import plotly.express as px
        except ImportError:
            # Optional fallback if Plotly is not installed (requires internet).
            try:
                original = pd.read_csv(EXACT_SNAPSHOT_CSV_URL)
                data_load_method = "Plotly public CSV over HTTPS"
            except Exception as exc:
                raise RuntimeError(
                    "Data unavailable: keep HW2_Gapminder_Data.csv next to this script, "
                    "or install plotly, or run with internet access."
                ) from exc
        else:
            original = px.data.gapminder().copy()
            data_load_method = "plotly.express bundled Gapminder snapshot"
        original["life70"] = (original["lifeExp"] >= 70).astype(int)
    original_rows = len(original)
    raw_missing_counts = original.isna().sum().to_dict()
    original_duplicate_rows = int(original.duplicated().sum())

    # Ignore geographic ISO identifiers. One record is a country-year observation.
    data = original[["country", "continent", "year", "lifeExp", "pop", "gdpPercap"]].copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["lifeExp"] = pd.to_numeric(data["lifeExp"], errors="coerce")
    data["pop"] = pd.to_numeric(data["pop"], errors="coerce")
    data["gdpPercap"] = pd.to_numeric(data["gdpPercap"], errors="coerce")
    data["country"] = data["country"].astype("string")
    data["continent"] = data["continent"].astype("string")

    # Inspect and remove exact duplicate records. No duplicates occur in this snapshot.
    data = data.drop_duplicates()
    data = data.drop_duplicates(subset=["country", "year"], keep="first")
    # A target cannot be defined when life expectancy is missing. GDP/pop need
    # positive values for log10; check these explicitly before transformation.
    data = data.dropna(subset=["lifeExp"])
    invalid = (data["pop"].notna() & (data["pop"] <= 0)) | (data["gdpPercap"].notna() & (data["gdpPercap"] <= 0))
    data.loc[invalid, ["pop", "gdpPercap"]] = np.nan

    # Explicit binary target: 1 if life expectancy at birth >= 70 years, else 0.
    data["life70"] = (data["lifeExp"] >= 70.0).astype("int64")
    if "life70" in original.columns:
        # The label is independently rebuilt from lifeExp, not trusted blindly.
        supplied = original.drop_duplicates(subset=["country", "year"])["life70"]
        if len(supplied) == len(data):
            assert np.array_equal(supplied.astype(int).to_numpy(), data["life70"].to_numpy()), "CSV target does not match lifeExp"
    # Deterministic transformations, not calculated using the test distribution.
    data["log10_population"] = np.log10(data["pop"])
    data["log10_gdp_per_capita"] = np.log10(data["gdpPercap"])

    # Never include lifeExp in the predictors: it DEFINES the label.
    X = data[ALL_FEATURES].copy()
    y = data["life70"].copy()
    assert len(data) >= 1000
    assert len(ALL_FEATURES) >= 5
    assert y.nunique() == 2

    stats = {
        "original_rows": int(original_rows),
        "rows_after_cleaning": int(len(data)),
        "raw_duplicate_rows": int(original_duplicate_rows),
        "raw_missing_counts": {str(k):int(v) for k,v in raw_missing_counts.items()},
        "feature_missing_counts": {str(k):int(v) for k,v in X.isna().sum().items()},
        "unique_countries": int(data["country"].nunique()),
        "unique_continents": int(data["continent"].nunique()),
        "years": [int(data["year"].min()), int(data["year"].max())],
        "class_counts": {str(i):int((y==i).sum()) for i in [0,1]},
        "class_fraction_positive": float(y.mean()),
        "original_data_portal": ORIGINAL_DATA_PORTAL,
        "data_access_date": DATA_ACCESSED_ON,
        "data_load_method": data_load_method,
        "csv_filename": DATA_CSV.name,
    }
    return data, X, y, stats


def make_preprocessor(numeric_features, categorical_features=None):
    num_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()), # FIT ONLY ON TRAIN DATA THROUGH PIPELINE
    ])
    transformers = [("num", num_pipeline, numeric_features)]
    if categorical_features:
        cat_pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipeline, categorical_features))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


def make_model(feature_set, C=1.0):
    if feature_set == "simple":
        prep = make_preprocessor(SIMPLE_FEATURES)
    elif feature_set == "full":
        prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    else:
        raise ValueError("feature_set must be simple or full")
    return Pipeline([
        ("preprocess", prep),
        # Default L2 penalty. C inverse penalty strength; intercept is unpenalized.
        ("model", LogisticRegression(C=C, solver="lbfgs",
                                      max_iter=5000, random_state=SEED)),
    ])


def evaluate(model, X_test, y_test):
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    values = {
        "accuracy":float(accuracy_score(y_test, prediction)),
        "precision":float(precision_score(y_test, prediction, zero_division=0)),
        "recall":float(recall_score(y_test, prediction, zero_division=0)),
        "f1":float(f1_score(y_test, prediction, zero_division=0)),
        "roc_auc":float(roc_auc_score(y_test, probability)),
        "confusion_matrix":confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
    }
    return values, probability, prediction


def create_figures(data, full_stats, reg_table):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    # Figure 1: observed test-set confusion matrix.
    cm = np.asarray(full_stats["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.9,3.7))
    im = ax.imshow(cm, cmap="Greys", vmin=0)
    ax.set_xticks([0,1], labels=["0: Under 70", "1: 70+"])
    ax.set_yticks([0,1], labels=["0: Under 70", "1: 70+"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    for (i,j), value in np.ndenumerate(cm):
        ax.text(j,i,str(value),ha="center",va="center",fontsize=14,
                color=("white" if cm[i,j] > cm.max()*0.55 else "black"))
    ax.set_title("Full-model test confusion matrix",fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR/"confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: C versus both test accuracy and coefficient size.
    fig, axs = plt.subplots(1,2,figsize=(8.4,3.3))
    rs=reg_table.sort_values("C")
    axs[0].plot(rs["C"],rs["test_accuracy"],marker="o",color="#303030")
    axs[0].set_xlabel("C (log scale)")
    axs[0].set_ylabel("Test accuracy")
    axs[0].set_xscale("log")
    axs[0].grid(alpha=.2)
    axs[1].plot(rs["C"],rs["coefficient_l2_norm"],marker="o",color="#303030")
    axs[1].set_xlabel("C (log scale)")
    axs[1].set_ylabel("L2 norm of coefficients")
    axs[1].set_xscale("log")
    axs[1].grid(alpha=.2)
    fig.suptitle("L2-regularized logistic regression: effect of C",fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR/"c_comparison.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, X, y, dataset_stats = load_and_clean()
    # Required stratified 70/30 split. The SAME split is used in every model.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)

    # Task 4: exactly two predictor variables, selected a priori.
    simple=make_model("simple", C=1.0)
    simple.fit(X_train[SIMPLE_FEATURES], y_train)
    simple_stats, _, _ = evaluate(simple,X_test[SIMPLE_FEATURES],y_test)
    numeric_names=simple.named_steps["preprocess"].get_feature_names_out()
    beta_simple=simple.named_steps["model"].coef_[0]
    simple_table=pd.DataFrame({
        "feature":SIMPLE_FEATURES,
        "beta_per_train_SD":beta_simple,
        "odds_ratio_per_train_SD":np.exp(beta_simple),
        "train_SD_original_feature": [float(X_train[n].std(ddof=0)) for n in SIMPLE_FEATURES],
    })

    # Task 5: full model, same split and preprocessing without leakage.
    full=make_model("full",C=1.0)
    full.fit(X_train, y_train)
    full_stats, full_proba, full_pred=evaluate(full,X_test,y_test)
    preview = pd.DataFrame({
        "original_row_index":X_test.index[:5].to_numpy(),
        "country":data.loc[X_test.index[:5],"country"].to_numpy(),
        "year":data.loc[X_test.index[:5],"year"].to_numpy(),
        "actual":y_test.iloc[:5].to_numpy(),
        "p_life70":full_proba[:5],
        "predicted":full_pred[:5],
    })

    # Task 6: full logistic model with three L2 penalty strengths.
    reg_rows=[]
    for C in [0.01,1.0,100.0]:
        model=make_model("full",C=C)
        model.fit(X_train,y_train)
        stat,_,_=evaluate(model,X_test,y_test)
        coeff=model.named_steps["model"].coef_.ravel()
        reg_rows.append({
            "C":float(C),
            "test_accuracy":stat["accuracy"],
            "test_f1":stat["f1"],
            "coefficient_l2_norm":float(np.linalg.norm(coeff)),
            "largest_absolute_coefficient":float(np.max(np.abs(coeff))),
            "nonzero_coefficients":int((np.abs(coeff)>1e-8).sum()),
        })
    reg_table=pd.DataFrame(reg_rows)
    # Fairer parameter selection: five-fold stratified CV on TRAINING ONLY.
    # Test scores remain reported for HW2 Task 6, but never select C using test.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows=[]
    for C in [0.01,1.0,100.0]:
        scores=cross_val_score(make_model("full", C=C), X_train, y_train,
                               cv=cv, scoring="accuracy", n_jobs=1)
        cv_rows.append({"C":float(C), "cv_accuracy_mean":float(scores.mean()),
                        "cv_accuracy_std":float(scores.std(ddof=1))})
    cv_table=pd.DataFrame(cv_rows)
    reg_table=reg_table.merge(cv_table,on="C",how="left")
    selected=reg_table.sort_values(["cv_accuracy_mean","coefficient_l2_norm"],
                                   ascending=[False,True]).iloc[0]

    # Extra robustness check (not a replacement for mandated stratified 70/30):
    # hold entire countries out to measure new-country transfer.
    group_split=GroupShuffleSplit(n_splits=1, test_size=0.30,random_state=SEED)
    gi,gj=next(group_split.split(X,y,groups=data["country"]))
    # Tune C again using ONLY the 99-country training partition. Do not
    # transfer a C selected on a different split containing held-out countries.
    group_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    group_scores = {
        float(C): float(cross_val_score(make_model("full", C=C),
                                       X.iloc[gi], y.iloc[gi], cv=group_cv,
                                       scoring="accuracy", n_jobs=1).mean())
        for C in [0.01, 1.0, 100.0]
    }
    group_C = max(group_scores, key=group_scores.get)
    group_model=make_model("full", C=group_C)
    group_model.fit(X.iloc[gi],y.iloc[gi])
    group_metrics,_,_=evaluate(group_model,X.iloc[gj],y.iloc[gj])
    group_check={"group_train_selected_C":float(group_C),
                 "group_train_CV_accuracy":float(group_scores[group_C]),
                 "train_rows":int(len(gi)), "test_rows":int(len(gj)),
                 "train_countries":int(data.iloc[gi]["country"].nunique()),
                 "test_countries":int(data.iloc[gj]["country"].nunique()),
                 "test_accuracy":group_metrics["accuracy"],
                 "test_f1":group_metrics["f1"],
                 "test_positive_share":float(y.iloc[gj].mean())}

    feature_coefficients=pd.DataFrame({
        "encoded_feature":full.named_steps["preprocess"].get_feature_names_out(),
        "beta":full.named_steps["model"].coef_[0],
    })
    feature_coefficients["abs_beta"]=feature_coefficients["beta"].abs()
    feature_coefficients=feature_coefficients.sort_values("abs_beta",ascending=False)

    simple_table.to_csv(OUTPUT_DIR/"simple_model_coefficients.csv",index=False)
    preview.to_csv(OUTPUT_DIR/"five_test_predictions.csv",index=False)
    reg_table.to_csv(OUTPUT_DIR/"c_comparison.csv",index=False)
    cv_table.to_csv(OUTPUT_DIR/"train_cv_comparison.csv",index=False)
    data[["country","continent","year","lifeExp","pop","gdpPercap","life70"]].to_csv(
        OUTPUT_DIR/"clean_data_snapshot.csv",index=False)
    feature_coefficients.to_csv(OUTPUT_DIR/"full_model_coefficients.csv",index=False)
    create_figures(data,full_stats,reg_table)
    summary={
        "dataset":dataset_stats,
        "split":{"train_size":int(len(y_train)),"test_size":int(len(y_test)),
                 "train_class_counts":{str(i):int((y_train==i).sum()) for i in [0,1]},
                 "test_class_counts":{str(i):int((y_test==i).sum()) for i in [0,1]}},
        "simple_model":{"metrics":simple_stats,"intercept":float(simple.named_steps["model"].intercept_[0]),
                        "coefficients":simple_table.to_dict(orient="records")},
        "full_model":{"metrics":full_stats,"five_predictions":preview.to_dict(orient="records"),
                       "encoded_feature_count":int(len(full.named_steps["preprocess"].get_feature_names_out()))},
        "regularization":reg_table.to_dict(orient="records"),
        "selected_C":float(selected["C"]),
        "selection_method":"highest training-only 5-fold stratified CV mean accuracy",
        "group_holdout_diagnostic":group_check,
        "continent_positive_rates":data.groupby("continent")["life70"].agg(["sum","count","mean"]).reset_index().to_dict(orient="records"),
        "year_positive_rates":data.groupby("year")["life70"].agg(["sum","count","mean"]).reset_index().to_dict(orient="records"),
    }
    with open(OUTPUT_DIR/"results.json","w",encoding="utf8") as f:
        json.dump(summary,f,indent=2,ensure_ascii=False)

    print("\nDATA DESCRIPTION")
    print(json.dumps(dataset_stats,indent=2))
    print("\nTRAIN/TEST:",summary["split"])
    print("\nSIMPLE MODEL (each numeric feature in TRAIN standard-deviation units)")
    print(simple_table.to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print("Simple-model accuracy:",round(simple_stats["accuracy"],5))
    print("\nFULL MODEL")
    print("Five held-out test examples:\n",preview.to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print("Metrics:",full_stats)
    print("Encoded feature count:",summary["full_model"]["encoded_feature_count"])
    print("\nREGULARIZATION COMPARISON")
    print(reg_table.to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print("TRAIN-ONLY 5-FOLD CROSS-VALIDATION")
    print(cv_table.to_string(index=False,float_format=lambda x:f"{x:.5f}"))
    print(f"Selected C based only on training CV: {selected['C']:g}")
    print("Country-held-out diagnostic:", group_check)
    print("\nReport materials and checks saved in:",OUTPUT_DIR)
    return summary


if __name__=="__main__":
    main()
