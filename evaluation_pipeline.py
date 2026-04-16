"""
Module 5 Week A — Integration: ML Evaluation Pipeline

Build a structured evaluation pipeline that compares 5 model
configurations using cross-validation with ColumnTransformer + Pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# --- 1. DATA LOADING & PREPARATION ---

def load_and_prepare(filepath="data/telecom_churn.csv"):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Please ensure the data exists.")
        return None

    df.columns = df.columns.str.strip()
    df = df.drop(columns=["customer_id", "customer_ID"], errors="ignore")

    # Detect target
    target_col = next((c for c in ["churn", "churned"] if c in df.columns), None)
    if not target_col:
        raise ValueError("Target column not found.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    if y.dtype == "object":
        y = y.map({"Yes": 1, "No": 0})
    
    return X, y

# --- 2. PREPROCESSING PIPELINE ---

def build_preprocessor():
    numeric_features = [
        "tenure", "monthly_charges", "total_charges",
        "num_support_calls", "senior_citizen",
        "has_partner", "has_dependents"
    ]

    categorical_features = [
        "gender", "contract_type", "internet_service",
        "payment_method"
    ]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

# --- 3. MODEL DEFINITIONS ---

def define_models():

    preprocessor = build_preprocessor()

    return {
        "LogReg": Pipeline([
            ('preprocessor', preprocessor),
            ('model', LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'))
        ]),

        "LogReg_L1": Pipeline([
            ('preprocessor', preprocessor),
            ('model', LogisticRegression(C=0.1, penalty='l1', solver='saga',
                                         max_iter=1000, random_state=42, class_weight='balanced'))
        ]),

        "Ridge": Pipeline([
            ('preprocessor', preprocessor),
            ('model', RidgeClassifier())
        ]),

        "Dummy_majority": Pipeline([
            ('preprocessor', preprocessor),
            ('model', DummyClassifier(strategy='most_frequent'))
        ]),

        "Dummy_random": Pipeline([
            ('preprocessor', preprocessor),
            ('model', DummyClassifier(strategy='stratified', random_state=42))
        ])
    }

# --- 4. EVALUATION FUNCTIONS ---

def evaluate_models(models, X, y, cv=5, random_state=42):
    results = []

    skf = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state
    )

    scoring = ["accuracy", "precision", "recall", "f1"]

    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=skf,
            scoring=scoring,
            n_jobs=-1
        )

        results.append({
            "model": name,
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "precision_mean": scores["test_precision"].mean(),
            "recall_mean": scores["test_recall"].mean(),
            "f1_mean": scores["test_f1"].mean()
        })

    return pd.DataFrame(results).sort_values(by="f1_mean", ascending=False)
def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    }, y_pred

# --- 5. MAIN EXECUTION ---

if __name__ == "__main__":
    data = load_and_prepare()
    if data:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        # Create 80/20 train/test split. The test set is held out for the
        # final evaluation in Task 5 — do not use it during cross-validation.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # CV Evaluation
        models_dict = define_models()
        results_df = evaluate_models(models_dict, X_train, y_train)
        
        print("\n=== Cross-Validation Results ===")
        print(results_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

        # Select winner
        best_model_name = results_df.iloc[0]["model"]
        best_pipeline = models_dict[best_model_name]
        print(f"\n🏆 Best Model: {best_model_name}")

        # Final Test
        metrics, y_pred = final_evaluation(best_pipeline, X_train, X_test, y_train, y_test)
        
        print("\n=== Final Test Results (Unseen Data) ===")
        for m, v in metrics.items(): print(f"{m}: {v:.4f}")

        # Visuals
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm).plot(cmap='Blues')
        plt.title(f"Confusion Matrix: {best_model_name}")
        plt.show()


"""
Recmmendation:
The best-performing model is logistic regression (L1 regularized), as it acheived the highest F1 score during cross-validation.
and maintiained strong performance on the test set. 
This model provides balances precision between precision and recall effectively,
which is crucial for our churn prediction task where both false positives and false negatives are important to consider. 
Accuracy: alone is not a reliable metric for this problem because the dataset is imbalanced (only ~27% churn rate).
the most_frequent dummy classifier can achieve high accuracy by always predicting the majority class (non-churn), but it fails to identify actual churners, resulting in poor precision and recall.
this is confirmed by the compareison with the dummy baseline, 
the most-frequent dummy shows inflated accuracy but near-zero recall which the stratified dummy reflects random performance to class distribution, 
the selected model sighificant outperforms both baselines in f1-score incdicating it learns meaningful chance 
although the improvement over the stratified baseline suggects the predictive singale in the current features is still limited .
 
The final test-set metrics are close to the cross-validation results, which suggests the model generalizes well and that the evaluation procedure is reliable."""
