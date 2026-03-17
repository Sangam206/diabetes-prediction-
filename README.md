# Diabetes Prediction Project

An end-to-end machine learning project designed to predict the likelihood of diabetes in patients based on various medical features. This project includes Exploratory Data Analysis (EDA), sophisticated preprocessing, hyperparameter optimization, and model interpretability.

## Features

The model uses the following patient information:

- **Demographics**: Gender, Age.
- **Medical History**: Hypertension, Heart Disease, Smoking History.
- **Biometric measures**: BMI, HbA1c Level, Blood Glucose Level.

## Project Workflow

1.  **Exploratory Data Analysis (EDA)**: Understanding data distributions, identifying outliers, and checking for missing values/duplicates.
2.  **Preprocessing**: Implementing robust pipelines using `ColumnTransformer` for:
    - Encoding categorical variables (e.g., `OneHotEncoder`).
    - Scaling numerical variables (e.g., `StandardScaler`).
3.  **Model Selection**: Testing various algorithms including:
    - Logistic Regression
    - Random Forest
    - XGBoost
4.  **Optimization**: Using **Optuna** for automated Bayesian hyperparameter tuning of the XGBoost model.
5.  **Ensembling**: Implementing a **StackingClassifier** to combine multiple models for improved accuracy and robustness.
6.  **Interpretability**: Utilizing **LIME** (Local Interpretable Model-agnostic Explanations) to explain individual predictions and understand which features drive the model's decision.

## Installation

Ensure you have Python installed, then install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

To explore the project and train the model:

1.  Open `final_diabetesmodel.ipynb` in Jupyter Notebook or Google Colab.
2.  Ensure `diabetes_data.csv` is in the `dataset` directory.
3.  Run the cells sequentially to perform EDA, training, and evaluation.

## Requirements

Main libraries used:

- `pandas`
- `numpy`
- `scikit-learn`
- `xgboost`
- `optuna`
- `lime`
- `matplotlib` & `seaborn`
