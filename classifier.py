"""
Data Classification Using AI — Iris Species Classifier
--------------------------------------------------------
A supervised learning pipeline (Project 2) that trains a machine
to recognize patterns in flower measurements and classify new
samples into one of three Iris species.

The IPO Framework:
1. INPUT    -> Load the Iris dataset, scale the features.
2. PROCESS  -> Split into train/test sets, train a KNN classifier.
3. OUTPUT   -> Predict on test data, validate with a confusion
               matrix and F1 score (not just raw accuracy).

Run it with:  python classifier.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score


RANDOM_STATE = 42
TEST_SIZE = 0.2   # 80/20 split, as shown in the training kit
K_NEIGHBORS = 5


def load_data():
    """Step 1 (Input): Load and understand the dataset."""
    iris = load_iris()
    X = iris.data            # 4 features: sepal length/width, petal length/width
    y = iris.target          # 3 classes: setosa, versicolor, virginica
    class_names = iris.target_names
    feature_names = iris.feature_names
    return X, y, class_names, feature_names


def explore_data(X, y, class_names, feature_names):
    """A quick look at the raw material before touching the pipeline."""
    print("=" * 60)
    print("   DATA CLASSIFICATION USING AI — Iris Benchmark")
    print("=" * 60)
    print(f"\nSamples: {X.shape[0]}  |  Features: {X.shape[1]}  |  Classes: {len(class_names)}")
    print(f"Features: {', '.join(feature_names)}")
    print(f"Classes:  {', '.join(class_names)}")

    unique, counts = np.unique(y, return_counts=True)
    print("\nClass balance:")
    for cls, count in zip(unique, counts):
        print(f"  {class_names[cls]:<12} -> {count} samples")


def scale_features(X_train, X_test):
    """The Gatekeeper Rule: scale features so no single dimension
    dominates the distance calculation that KNN relies on."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    # Important: transform (not fit_transform) on test data, so the
    # test set never leaks information into the scaling itself.
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def split_data(X, y):
    """Step 2 (Process): Structural Integrity — shuffle and split
    into training (pattern recognition) and testing (validation) sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=y  # keeps class balance consistent across both sets
    )
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, k=K_NEIGHBORS):
    """Step 2 (Process): Instantiate and fit a K-Nearest Neighbors
    classifier. The model 'memorizes the map' of training points."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, class_names):
    """Step 3 (Output): Predict, then validate beyond raw accuracy
    using a confusion matrix and F1 score, since accuracy alone can
    be misleading ('the accuracy mirage')."""
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    cm = confusion_matrix(y_test, predictions)

    print("\n" + "-" * 60)
    print("OUTPUT VALIDATION")
    print("-" * 60)
    print(f"\nAccuracy: {acc * 100:.2f}%")
    print(f"F1 Score (macro avg): {f1:.3f}")

    print("\nConfusion Matrix:")
    print("(rows = actual class, columns = predicted class)\n")
    header = "             " + "  ".join(f"{name[:10]:<10}" for name in class_names)
    print(header)
    for i, row in enumerate(cm):
        row_label = f"{class_names[i][:10]:<13}"
        row_values = "  ".join(f"{val:<10}" for val in row)
        print(row_label + row_values)

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, predictions, target_names=class_names))

    return predictions


def predict_new_sample(model, scaler, feature_names, class_names):
    """Bonus: classify a brand-new, unseen flower measurement —
    proving the model generalizes, not just memorizes."""
    print("-" * 60)
    print("TRY A NEW SAMPLE")
    print("-" * 60)
    print(f"Enter 4 measurements in cm, in this order:")
    print(f"  {', '.join(feature_names)}\n")

    raw = input("Measurements (comma-separated), or press Enter to skip: ").strip()
    if not raw:
        print("Skipped.")
        return

    try:
        values = [float(v.strip()) for v in raw.split(",")]
        if len(values) != 4:
            print("Error: please provide exactly 4 numeric values.")
            return
    except ValueError:
        print("Error: all values must be numbers.")
        return

    sample = np.array(values).reshape(1, -1)
    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)[0]
    probabilities = model.predict_proba(sample_scaled)[0]

    print(f"\nPredicted species: {class_names[prediction]}")
    print("Confidence breakdown:")
    for name, prob in zip(class_names, probabilities):
        print(f"  {name:<12} {prob * 100:.1f}%")


def main():
    X, y, class_names, feature_names = load_data()
    explore_data(X, y, class_names, feature_names)

    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"\nTrain/Test split: {len(X_train)} training samples, {len(X_test)} testing samples")

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    model = train_model(X_train_scaled, y_train, k=K_NEIGHBORS)
    print(f"Model: KNeighborsClassifier (k={K_NEIGHBORS})")

    evaluate_model(model, X_test_scaled, y_test, class_names)

    predict_new_sample(model, scaler, feature_names, class_names)


if __name__ == "__main__":
    main()