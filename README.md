# Titanic Prediction

This project builds a machine learning workflow for the Kaggle Titanic survival prediction task. It includes exploratory data analysis, feature engineering, model comparison, Random Forest tuning, and final test-set prediction output in Kaggle submission format.

## Project Structure

```text
.
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── gender_submission.csv
│   ├── preprocessed_train_data.csv
│   └── random_forest_submission.csv
├── eda_results/
│   ├── missing_values_after_feature_engineering.csv
│   ├── survival_ratio_by_*.csv
│   ├── survival_ratio_features_part_1.png
│   └── survival_ratio_features_part_2.png
├── model_results/
│   ├── model_comparison.csv
│   ├── model_comparison_details.txt
│   ├── tuned_random_forest_metrics.csv
│   └── tuned_random_forest_details.txt
├── eda_titanic.py
├── train_random_forest.py
└── predict_test_random_forest.py
```

## Features

The preprocessing script creates several model-ready features:

- `FamilySize`: combines `SibSp` and `Parch`
- `Deck`: extracts cabin deck from `Cabin`, using `Unknown` for missing cabins
- `Title`: extracts passenger title from `Name`, with rare titles grouped together
- `Age`: imputes missing ages using median age by `Title`, `Sex`, and `Pclass`

The final preprocessed training data is saved as:

```text
data/preprocessed_train_data.csv
```

## Scripts

### 1. EDA and Preprocessing

```bash
python eda_titanic.py
```

This script:

- loads `data/train.csv`
- performs feature engineering
- imputes missing ages
- saves missing-value counts
- saves survival-ratio tables and two grouped plots
- saves the processed train data

### 2. Model Training and Comparison

```bash
python train_random_forest.py
```

This script compares:

- Logistic Regression
- Decision Tree
- Random Forest
- SVM

It also tunes the Random Forest model with `RandomizedSearchCV`.

Model results are saved in:

```text
model_results/
```

### 3. Test Prediction

```bash
python predict_test_random_forest.py
```

This script trains the tuned Random Forest model on the processed training data, applies the same feature engineering to `data/test.csv`, and saves:

```text
data/random_forest_submission.csv
```

The output format matches Kaggle's required submission format:

```text
PassengerId,Survived
```

## Current Result

The submitted Kaggle score for this workflow was:

```text
0.7703
```

## Requirements

This project uses:

- Python
- pandas
- matplotlib
- seaborn
- scikit-learn

Install dependencies with:

```bash
pip install pandas matplotlib seaborn scikit-learn
```

## Run Full Workflow

```bash
python eda_titanic.py
python train_random_forest.py
python predict_test_random_forest.py
```

Then submit:

```text
data/random_forest_submission.csv
```
