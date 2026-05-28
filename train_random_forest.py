import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


DATA_PATH = "data/preprocessed_train_data.csv"
MODEL_RESULTS_DIR = "model_results"
RANDOM_STATE = 42


def load_data():
    return pd.read_csv(DATA_PATH)


CATEGORICAL_FEATURES = ["Sex", "Embarked", "Deck", "Title"]
NUMERIC_FEATURES = ["Pclass", "Age", "Fare", "FamilySize"]


def build_preprocessor(scale_numeric=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ]
    )
    return preprocessor


def build_pipeline(model, scale_numeric=False):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", model),
        ]
    )


def build_models():
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            scale_numeric=True,
        ),
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
            )
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_split=4,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
            )
        ),
        "SVM": build_pipeline(
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
            scale_numeric=True,
        ),
    }


def evaluate_models(models, x_train, x_valid, y_train, y_valid):
    results = []
    detailed_reports = {}

    for model_name, pipeline in models.items():
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_valid)

        results.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_valid, y_pred),
                "precision": precision_score(y_valid, y_pred),
                "recall": recall_score(y_valid, y_pred),
                "f1_score": f1_score(y_valid, y_pred),
            }
        )
        detailed_reports[model_name] = {
            "classification_report": classification_report(y_valid, y_pred),
            "confusion_matrix": confusion_matrix(y_valid, y_pred),
        }

    comparison = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    return comparison, detailed_reports


def save_model_comparison(comparison, detailed_reports):
    os.makedirs(MODEL_RESULTS_DIR, exist_ok=True)

    comparison_path = os.path.join(MODEL_RESULTS_DIR, "model_comparison.csv")
    comparison.to_csv(comparison_path, index=False)

    print("Model comparison:")
    print(comparison)
    print(f"\nSaved {comparison_path}")

    report_path = os.path.join(MODEL_RESULTS_DIR, "model_comparison_details.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Model comparison:\n")
        file.write(comparison.to_string(index=False))
        file.write("\n\n")

        for model_name, report_info in detailed_reports.items():
            file.write(f"{model_name}\n")
            file.write("=" * len(model_name))
            file.write("\nClassification report:\n")
            file.write(report_info["classification_report"])
            file.write("\nConfusion matrix:\n")
            file.write(str(report_info["confusion_matrix"]))
            file.write("\n\n")

    print(f"Saved {report_path}")
    print(f"\nBest model by accuracy: {comparison.iloc[0]['model']}")


def tune_random_forest(x_train, y_train):
    random_forest_pipeline = build_pipeline(
        RandomForestClassifier(random_state=RANDOM_STATE)
    )

    parameter_distributions = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [3, 5, 7, 10, None],
        "model__min_samples_split": [2, 4, 8, 12],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", "log2", None],
        "model__class_weight": [None, "balanced"],
    }

    search = RandomizedSearchCV(
        estimator=random_forest_pipeline,
        param_distributions=parameter_distributions,
        n_iter=40,
        scoring="accuracy",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    return search


def save_tuned_random_forest_results(search, x_valid, y_valid):
    os.makedirs(MODEL_RESULTS_DIR, exist_ok=True)

    y_pred = search.best_estimator_.predict(x_valid)
    metrics = {
        "model": "Tuned Random Forest",
        "validation_accuracy": accuracy_score(y_valid, y_pred),
        "validation_precision": precision_score(y_valid, y_pred),
        "validation_recall": recall_score(y_valid, y_pred),
        "validation_f1_score": f1_score(y_valid, y_pred),
        "best_cv_accuracy": search.best_score_,
    }

    metrics_path = os.path.join(MODEL_RESULTS_DIR, "tuned_random_forest_metrics.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    details_path = os.path.join(MODEL_RESULTS_DIR, "tuned_random_forest_details.txt")
    with open(details_path, "w", encoding="utf-8") as file:
        file.write("Best RandomizedSearchCV parameters:\n")
        for parameter, value in search.best_params_.items():
            file.write(f"{parameter}: {value}\n")

        file.write(f"\nBest cross-validation accuracy: {search.best_score_:.4f}\n")
        file.write(f"Validation accuracy: {metrics['validation_accuracy']:.4f}\n\n")
        file.write("Classification report:\n")
        file.write(classification_report(y_valid, y_pred))
        file.write("\nConfusion matrix:\n")
        file.write(str(confusion_matrix(y_valid, y_pred)))

    print("\nTuned Random Forest:")
    print(pd.DataFrame([metrics]))
    print("\nBest parameters:")
    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")
    print(f"\nSaved {metrics_path}")
    print(f"Saved {details_path}")


def main():
    data = load_data()

    x = data.drop(columns=["Survived"])
    y = data["Survived"]

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_models()
    comparison, detailed_reports = evaluate_models(models, x_train, x_valid, y_train, y_valid)
    save_model_comparison(comparison, detailed_reports)

    random_forest_search = tune_random_forest(x_train, y_train)
    save_tuned_random_forest_results(random_forest_search, x_valid, y_valid)


if __name__ == "__main__":
    main()
