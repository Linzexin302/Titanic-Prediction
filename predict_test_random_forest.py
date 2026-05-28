import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TRAIN_PATH = "data/preprocessed_train_data.csv"
TEST_PATH = "data/test.csv"
SUBMISSION_PATH = "data/random_forest_submission.csv"
RANDOM_STATE = 42

CATEGORICAL_FEATURES = ["Sex", "Embarked", "Deck", "Title"]
NUMERIC_FEATURES = ["Pclass", "Age", "Fare", "FamilySize"]


def normalize_title(series):
    return series.replace(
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


def add_features(df):
    data = df.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["Deck"] = data["Cabin"].str[0].fillna("Unknown")
    data["Title"] = normalize_title(data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False))
    return data


def impute_test_age(test_features, train_data):
    data = test_features.copy()

    title_age = train_data.groupby(["Title", "Sex", "Pclass"])["Age"].median()
    sex_class_age = train_data.groupby(["Sex", "Pclass"])["Age"].median()
    global_age = train_data["Age"].median()

    def fill_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]

        title_key = (row["Title"], row["Sex"], row["Pclass"])
        if title_key in title_age.index and pd.notna(title_age.loc[title_key]):
            return title_age.loc[title_key]

        sex_class_key = (row["Sex"], row["Pclass"])
        if sex_class_key in sex_class_age.index and pd.notna(sex_class_age.loc[sex_class_key]):
            return sex_class_age.loc[sex_class_key]

        return global_age

    data["Age"] = data.apply(fill_age, axis=1)
    return data


def build_tuned_random_forest_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=8,
        min_samples_leaf=1,
        max_features=None,
        class_weight=None,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main():
    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    x_train = train_data.drop(columns=["Survived"])
    y_train = train_data["Survived"]

    test_features = add_features(test_data)
    test_features = impute_test_age(test_features, train_data)
    x_test = test_features[CATEGORICAL_FEATURES + NUMERIC_FEATURES]

    pipeline = build_tuned_random_forest_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    submission = pd.DataFrame(
        {
            "PassengerId": test_data["PassengerId"],
            "Survived": predictions.astype(int),
        }
    )
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
