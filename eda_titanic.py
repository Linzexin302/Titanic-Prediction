import os
from glob import glob

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


TRAIN_PATH = "data/train.csv"
PREPROCESSED_TRAIN_PATH = "data/preprocessed_train_data.csv"
OUTPUT_DIR = "eda_results"

sns.set_theme(style="whitegrid", palette="Set2")


def load_train_data():
    return pd.read_csv(TRAIN_PATH)


def feature_engineering(df):
    eda = df.copy()
    eda["FamilySize"] = eda["SibSp"] + eda["Parch"] + 1
    eda["Deck"] = eda["Cabin"].str[0].fillna("Unknown")
    eda["Title"] = eda["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
    eda["Title"] = eda["Title"].replace(
        {
            "Mlle": "Miss",
            "Ms": "Miss",
            "Mme": "Mrs",
            "Lady": "Rare",
            "Countess": "Rare",
            "Capt": "Rare",
            "Col": "Rare",
            "Don": "Rare",
            "Dona": "Rare",
            "Dr": "Rare",
            "Jonkheer": "Rare",
            "Major": "Rare",
            "Rev": "Rare",
            "Sir": "Rare",
        }
    )
    eda["Age"] = eda["Age"].fillna(eda.groupby(["Title", "Sex", "Pclass"])["Age"].transform("median"))
    eda["Age"] = eda["Age"].fillna(eda.groupby(["Sex", "Pclass"])["Age"].transform("median"))
    eda["Age"] = eda["Age"].fillna(eda["Age"].median())
    return eda


def clean_data(df):
    analysis_cols = ["Survived", "Pclass", "Sex", "Age", "Fare", "Embarked", "FamilySize", "Deck", "Title"]
    return df[analysis_cols].dropna(subset=["Embarked"])


def save_missing_values_after_feature_engineering(df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    missing_values = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_ratio": df.isna().mean(),
        }
    ).sort_values("missing_count", ascending=False)

    output_path = os.path.join(OUTPUT_DIR, "missing_values_after_feature_engineering.csv")
    missing_values.to_csv(output_path)
    print(f"Saved {output_path}")


def survival_ratio_by_feature(df, feature):
    return (
        df.groupby(feature)["Survived"]
        .agg(passenger_count="count", survival_ratio="mean")
        .sort_values("survival_ratio", ascending=False)
    )


def survival_ratio_by_binned_feature(df, feature, bins, labels):
    binned_feature = f"{feature}Group"
    grouped = df.copy()
    grouped[binned_feature] = pd.cut(grouped[feature], bins=bins, labels=labels, include_lowest=True)
    grouped[binned_feature] = grouped[binned_feature].cat.add_categories("Unknown").fillna("Unknown")
    return survival_ratio_by_feature(grouped, binned_feature)


def remove_old_survival_outputs():
    patterns = [
        os.path.join(OUTPUT_DIR, "survival_ratio_by_*.csv"),
        os.path.join(OUTPUT_DIR, "survival_ratio_by_*.png"),
        os.path.join(OUTPUT_DIR, "survival_ratio_features_part_*.png"),
    ]
    for pattern in patterns:
        for output_path in glob(pattern):
            os.remove(output_path)


def plot_survival_ratio_group(feature_tables, feature_names, filename, nrows, ncols):
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for ax, feature_name in zip(axes, feature_names):
        table = feature_tables[feature_name]
        plot_data = table.reset_index()
        x_col = plot_data.columns[0]

        sns.barplot(data=plot_data, x=x_col, y="survival_ratio", ax=ax)
        ax.set_title(f"Survival Ratio by {feature_name}")
        ax.set_xlabel(feature_name)
        ax.set_ylabel("Survival Ratio")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=30)

    for ax in axes[len(feature_names) :]:
        ax.axis("off")

    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")


def save_survival_ratios(df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    remove_old_survival_outputs()

    feature_tables = {
        "Pclass": survival_ratio_by_feature(df, "Pclass"),
        "Sex": survival_ratio_by_feature(df, "Sex"),
        "Embarked": survival_ratio_by_feature(df, "Embarked"),
        "Title": survival_ratio_by_feature(df, "Title"),
        "FamilySize": survival_ratio_by_feature(df, "FamilySize"),
        "Deck": survival_ratio_by_feature(df, "Deck"),
        "AgeGroup": survival_ratio_by_binned_feature(
            df,
            "Age",
            bins=[0, 12, 18, 35, 60, 100],
            labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"],
        ),
        "FareGroup": survival_ratio_by_binned_feature(
            df,
            "Fare",
            bins=[-1, 10, 30, 100, 600],
            labels=["Low", "Medium", "High", "VeryHigh"],
        ),
    }
    output_names = {
        "Pclass": "pclass",
        "Sex": "sex",
        "Embarked": "embarked",
        "Title": "title",
        "FamilySize": "family_size",
        "Deck": "deck",
        "AgeGroup": "age_group",
        "FareGroup": "fare_group",
    }

    for feature_name, table in feature_tables.items():
        filename = f"survival_ratio_by_{output_names[feature_name]}.csv"
        output_path = os.path.join(OUTPUT_DIR, filename)
        table.to_csv(output_path)
        print(f"Saved {output_path}")

    plot_survival_ratio_group(
        feature_tables,
        feature_names=["Pclass", "Sex", "Embarked", "Title"],
        filename="survival_ratio_features_part_1.png",
        nrows=2,
        ncols=2,
    )
    plot_survival_ratio_group(
        feature_tables,
        feature_names=["FamilySize", "Deck", "AgeGroup", "FareGroup"],
        filename="survival_ratio_features_part_2.png",
        nrows=2,
        ncols=2,
    )


def save_preprocessed_train_data(df):
    df.to_csv(PREPROCESSED_TRAIN_PATH, index=False)
    print(f"Saved {PREPROCESSED_TRAIN_PATH}")


def main():
    train = load_train_data()
    engineered = feature_engineering(train)
    save_missing_values_after_feature_engineering(engineered)
    cleaned = clean_data(engineered)
    save_preprocessed_train_data(cleaned)
    save_survival_ratios(cleaned)


if __name__ == "__main__":
    main()
