"""Train and evaluate a Random Forest mushroom classifier.

This script is a modularized version of notebooks/LabProject.ipynb.
It preserves the notebook's preprocessing and model configuration.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DATA_PATH = Path("data/raw/mushrooms.csv")
TARGET_COLUMN = "class"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100


def load_data(path: Path) -> pd.DataFrame:
    """Load the mushroom dataset from CSV."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Place mushrooms.csv in data/raw/."
        )
    return pd.read_csv(path)


def encode_data(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """Encode target and categorical features as in the original notebook."""
    encoded = df.copy()

    target_encoder = LabelEncoder()
    encoded[TARGET_COLUMN] = target_encoder.fit_transform(encoded[TARGET_COLUMN])

    feature_encoder = LabelEncoder()
    for column in encoded.columns:
        if column != TARGET_COLUMN:
            encoded[column] = feature_encoder.fit_transform(encoded[column])

    return encoded, target_encoder


def prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create feature matrix and target vector."""
    if "veil-type" in df.columns:
        df = df.drop(columns=["veil-type"])

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the notebook's stratified 80/20 split."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Train the notebook's Random Forest model."""
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_encoder: LabelEncoder,
) -> None:
    """Print classification report and display confusion matrix."""
    y_pred = model.predict(X_test)

    print("\nModel trained successfully!")
    print("--- Classification Report ---")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=target_encoder.classes_,
        )
    )

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_encoder.classes_,
        yticklabels=target_encoder.classes_,
    )
    plt.title("Confusion Matrix - Mushroom Classification")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Display the original class distribution visualization."""
    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET_COLUMN, data=df)
    plt.title("Distribution of Edible vs Poisonous Mushrooms")
    plt.xlabel("Class (e = Edible, p = Poisonous)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Run the complete mushroom classification workflow."""
    df = load_data(DATA_PATH)

    print(f"Dataset Shape: {df.shape}")
    print(df.head())

    print("--- Dataset Information ---")
    df.info()

    print("\n--- Class Distribution ---")
    print(df[TARGET_COLUMN].value_counts())

    plot_class_distribution(df)

    df_encoded, target_encoder = encode_data(df)
    print("--- Data Sample After Encoding ---")
    print(df_encoded.head())

    X, y = prepare_features(df_encoded)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Training Set Shape: {X_train.shape}")
    print(f"Testing Set Shape: {X_test.shape}")

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, target_encoder)


if __name__ == "__main__":
    main()
