# Practical 1 - PS-1: Iris Pattern Recognition
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def extract_species_patterns(features, targets, target_names):
    overall_mean = features.mean(axis=0)
    patterns = {}

    for class_index, class_name in enumerate(target_names):
        class_rows = features[targets == class_index]
        class_mean = class_rows.mean(axis=0)
        dominant_feature = int(np.argmax(np.abs(class_mean - overall_mean)))
        patterns[class_name] = {
            "mean_pattern": class_mean,
            "dominant_feature_index": dominant_feature,
        }

    return patterns


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    patterns = extract_species_patterns(X, y, iris.target_names)

    fig, ax = plt.subplots(figsize=(8, 5))
    class_means = [patterns[name]["mean_pattern"] for name in iris.target_names]
    feature_positions = np.arange(len(iris.feature_names))
    bar_width = 0.25
    for index, species_name in enumerate(iris.target_names):
        ax.bar(
            feature_positions + index * bar_width,
            class_means[index],
            width=bar_width,
            label=species_name,
        )
    ax.set_xticks(feature_positions + bar_width)
    ax.set_xticklabels(iris.feature_names, rotation=20, ha="right")
    ax.set_ylabel("Mean feature value")
    ax.set_title("Iris species pattern means")
    ax.legend()
    save_plot(fig)

    print("PS-1: Iris Pattern Recognition")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nExtracted species patterns:")

    for species_name, details in patterns.items():
        mean_pattern = np.round(details["mean_pattern"], 2)
        dominant_feature = iris.feature_names[details["dominant_feature_index"]]
        print(f"- {species_name}: mean={mean_pattern}, dominant_feature={dominant_feature}")

    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=iris.target_names))


if __name__ == "__main__":
    main()


# Practical 2 - PS-2: 20 Newsgroups Text Classification
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def load_dataset():
    try:
        train = fetch_20newsgroups(
            subset="train",
            remove=("headers", "footers", "quotes"),
        )
        test = fetch_20newsgroups(
            subset="test",
            remove=("headers", "footers", "quotes"),
        )
        return train.data, train.target, test.data, test.target, train.target_names
    except Exception:
        docs = [
            "The rocket reached orbit after successful launch from NASA station.",
            "A new graphics card improves rendering speed in 3D scenes.",
            "The team scored a late goal and won the hockey match.",
            "The discussion focused on religion, faith, and ethics.",
        ] * 20
        labels = [0, 1, 2, 3] * 20
        names = ["sci.space", "comp.graphics", "rec.sport.hockey", "talk.religion.misc"]
        split = 60
        return docs[:split], labels[:split], docs[split:], labels[split:], names


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    X_train, y_train, X_test, y_test, target_names = load_dataset()

    model = make_pipeline(
        TfidfVectorizer(stop_words="english", max_features=5000),
        MultinomialNB(),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    label_limit = min(10, len(target_names))
    counts = [sum(label == class_index for label in y_test) for class_index in range(label_limit)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(label_limit), counts, color="tab:blue")
    ax.set_xticks(range(label_limit))
    ax.set_xticklabels(target_names[:label_limit], rotation=45, ha="right")
    ax.set_ylabel("Document count")
    ax.set_title("Test-set category distribution")
    save_plot(fig)

    print("PS-2: 20 Newsgroups Text Classification")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=target_names, zero_division=0))


if __name__ == "__main__":
    main()


# Practical 3 - PS-3: Wine Quality Gaussian Model
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def generate_synthetic_wine_data(sample_count=600, random_state=42):
    rng = np.random.default_rng(random_state)
    acidity = rng.normal(loc=6.8, scale=0.6, size=sample_count)
    sugar = rng.normal(loc=5.2, scale=1.5, size=sample_count)
    alcohol = rng.normal(loc=10.8, scale=1.1, size=sample_count)

    quality_score = 0.8 * alcohol - 0.5 * sugar - 0.3 * acidity + rng.normal(0, 0.7, sample_count)
    quality_label = (quality_score > np.median(quality_score)).astype(int)

    X = np.column_stack([acidity, sugar, alcohol])
    y = quality_label
    return X, y


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    X, y = generate_synthetic_wine_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(X[:, 0], X[:, 2], c=y, cmap="coolwarm", alpha=0.7)
    ax.set_xlabel("Acidity")
    ax.set_ylabel("Alcohol")
    ax.set_title("Synthetic wine samples by quality class")
    save_plot(fig)

    print("PS-3: Wine Quality Gaussian Model")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nEstimated Gaussian means for each class:")
    print(np.round(model.theta_, 3))
    print("\nEstimated Gaussian variances for each class:")
    print(np.round(model.var_, 3))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["low_quality", "high_quality"]))


if __name__ == "__main__":
    main()


# Practical 4 - PS-4: Handwritten Digit Recognition using Bayes Decision Theory
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml, load_digits
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def load_mnist_like_data():
    try:
        X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
        y = y.astype(int)
        sample_size = 12000
        X = X[:sample_size] / 255.0
        y = y[:sample_size]
        dataset_name = "MNIST"
    except Exception:
        digits = load_digits()
        X = digits.data / 16.0
        y = digits.target
        dataset_name = "sklearn digits fallback"

    return X, y, dataset_name


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    X, y, dataset_name = load_mnist_like_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test[:1])[0]
    bayes_decision = int(np.argmax(probabilities))

    side = int(np.sqrt(X_test.shape[1]))
    figure, axes = plt.subplots(2, 5, figsize=(10, 5))
    for axis, image, predicted_label in zip(axes.ravel(), X_test[:10], predictions[:10]):
        axis.imshow(image.reshape(side, side), cmap="gray")
        axis.set_title(f"Pred: {predicted_label}")
        axis.axis("off")
    figure.suptitle(f"Sample digit predictions from {dataset_name}")
    save_plot(figure)

    print("PS-4: Handwritten Digit Recognition using Bayes Decision Theory")
    print(f"Dataset used: {dataset_name}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"First sample posterior probabilities: {np.round(probabilities, 4)}")
    print(f"Bayes-optimal class under 0-1 loss: {bayes_decision}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))


if __name__ == "__main__":
    main()


# Practical 5 - PS-5: KDD Cup 1999 Anomaly Detection
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_kddcup99, make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_columns(X):
    numeric_indices = []
    categorical_indices = []

    for column_index in range(X.shape[1]):
        try:
            X[:, column_index].astype(float)
            numeric_indices.append(column_index)
        except ValueError:
            categorical_indices.append(column_index)

    return numeric_indices, categorical_indices


def load_kdd_data():
    try:
        dataset = fetch_kddcup99(subset="SA", percent10=True, shuffle=True, random_state=42)
        X = dataset.data[:3000]
        y = (dataset.target[:3000] != b"normal.").astype(int)
        dataset_name = "KDD Cup 1999"
    except Exception:
        normal_data, _ = make_blobs(n_samples=2500, centers=1, n_features=10, cluster_std=1.5, random_state=42)
        anomaly_data = np.random.uniform(low=-10, high=10, size=(500, 10))
        X = np.vstack([normal_data, anomaly_data]).astype(object)
        y = np.array([0] * len(normal_data) + [1] * len(anomaly_data))
        dataset_name = "synthetic network traffic fallback"

    return X, y, dataset_name


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    X, y, dataset_name = load_kdd_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    numeric_indices, categorical_indices = split_columns(X_train)
    transformers = []

    if numeric_indices:
        transformers.append(("num", StandardScaler(), numeric_indices))
    if categorical_indices:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_indices))

    preprocessor = ColumnTransformer(transformers=transformers)

    normal_train = X_train[y_train == 0]
    train_features = preprocessor.fit_transform(normal_train)
    test_features = preprocessor.transform(X_test)

    if hasattr(train_features, "toarray"):
        train_features = train_features.toarray()
        test_features = test_features.toarray()

    model = IsolationForest(contamination=0.15, random_state=42)
    model.fit(train_features)

    anomaly_scores = model.decision_function(test_features)
    raw_predictions = model.predict(test_features)
    predicted_labels = np.where(raw_predictions == -1, 1, 0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(anomaly_scores[y_test == 0], bins=20, alpha=0.7, label="normal")
    ax.hist(anomaly_scores[y_test == 1], bins=20, alpha=0.7, label="anomaly")
    ax.set_xlabel("Isolation Forest score")
    ax.set_ylabel("Sample count")
    ax.set_title("Anomaly score distribution")
    ax.legend()
    save_plot(fig)

    print("PS-5: KDD Cup 1999 Anomaly Detection")
    print(f"Dataset used: {dataset_name}")
    print("\nClassification report:")
    print(classification_report(y_test, predicted_labels, target_names=["normal", "anomaly"], zero_division=0))


if __name__ == "__main__":
    main()


# Practical 6 - PS-6: Hybrid Multimodal Pattern Recognition
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_synthetic_mimic_like_data(sample_count=400, random_state=42):
    rng = np.random.default_rng(random_state)
    symptom_templates = np.array(
        [
            "patient stable and improving",
            "shortness of breath with chest discomfort",
            "fever and possible infection",
            "confusion with low blood pressure",
        ]
    )
    admission_types = np.array(["emergency", "urgent", "elective"])

    text = rng.choice(symptom_templates, size=sample_count)
    heart_rate = rng.normal(90, 15, size=sample_count)
    systolic_bp = rng.normal(118, 18, size=sample_count)
    admission = rng.choice(admission_types, size=sample_count, p=[0.5, 0.3, 0.2])

    risk = (
        (heart_rate > 100)
        | (systolic_bp < 100)
        | np.isin(text, ["shortness of breath with chest discomfort", "confusion with low blood pressure"])
        | (admission == "emergency")
    ).astype(int)

    X = np.empty((sample_count, 4), dtype=object)
    X[:, 0] = text
    X[:, 1] = heart_rate
    X[:, 2] = systolic_bp
    X[:, 3] = admission

    return X, risk


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    X, y = build_synthetic_mimic_like_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(), 0),
            ("num", StandardScaler(), [1, 2]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), [3]),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        X[:, 1].astype(float),
        X[:, 2].astype(float),
        c=y,
        cmap="coolwarm",
        alpha=0.7,
    )
    ax.set_xlabel("Heart rate")
    ax.set_ylabel("Systolic BP")
    ax.set_title("Synthetic multimodal risk distribution")
    ax.legend(*scatter.legend_elements(), title="Risk")
    save_plot(fig)

    print("PS-6: Hybrid Multimodal Pattern Recognition")
    print("Dataset used: synthetic MIMIC-III style data")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["low_risk", "high_risk"]))


if __name__ == "__main__":
    main()


# Practical 7 - PS-7: Asia Bayesian Network
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


VARIABLES = [
    "asia",
    "smoking",
    "tuberculosis",
    "lung_cancer",
    "bronchitis",
    "either",
    "xray",
    "dyspnea",
]


def probability(variable, value, state):
    if variable == "asia":
        return 0.01 if value else 0.99
    if variable == "smoking":
        return 0.5 if value else 0.5
    if variable == "tuberculosis":
        p_true = 0.05 if state["asia"] else 0.01
        return p_true if value else 1 - p_true
    if variable == "lung_cancer":
        p_true = 0.1 if state["smoking"] else 0.01
        return p_true if value else 1 - p_true
    if variable == "bronchitis":
        p_true = 0.6 if state["smoking"] else 0.3
        return p_true if value else 1 - p_true
    if variable == "either":
        p_true = 1.0 if (state["tuberculosis"] or state["lung_cancer"]) else 0.0
        return p_true if value else 1 - p_true
    if variable == "xray":
        p_true = 0.98 if state["either"] else 0.05
        return p_true if value else 1 - p_true
    if variable == "dyspnea":
        if state["either"] and state["bronchitis"]:
            p_true = 0.9
        elif state["either"] and not state["bronchitis"]:
            p_true = 0.7
        elif not state["either"] and state["bronchitis"]:
            p_true = 0.8
        else:
            p_true = 0.1
        return p_true if value else 1 - p_true
    raise ValueError(f"Unknown variable: {variable}")


def joint_probability(state):
    total = 1.0
    for variable in VARIABLES:
        total *= probability(variable, state[variable], state)
    return total


def posterior(query_var, evidence):
    hidden_vars = [var for var in VARIABLES if var != query_var and var not in evidence]
    results = {}

    for query_value in [False, True]:
        total = 0.0
        for values in product([False, True], repeat=len(hidden_vars)):
            state = dict(evidence)
            state[query_var] = query_value
            state.update(dict(zip(hidden_vars, values)))
            total += joint_probability(state)
        results[query_value] = total

    normalizer = results[False] + results[True]
    return {key: value / normalizer for key, value in results.items()}


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    evidence = {"smoking": True, "xray": True, "dyspnea": True}
    lung_cancer_posterior = posterior("lung_cancer", evidence)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["False", "True"], [lung_cancer_posterior[False], lung_cancer_posterior[True]], color=["tab:green", "tab:red"])
    ax.set_ylabel("Posterior probability")
    ax.set_title("Posterior of lung cancer")
    save_plot(fig)

    print("PS-7: Asia Bayesian Network")
    print(f"Evidence: {evidence}")
    print("Posterior probability of lung cancer:")
    print(f"P(lung_cancer=True | evidence) = {lung_cancer_posterior[True]:.4f}")
    print(f"P(lung_cancer=False | evidence) = {lung_cancer_posterior[False]:.4f}")


if __name__ == "__main__":
    main()


# Practical 8 - PS-8: Gaussian Mixture Model with EM for Digits
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mode
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def cluster_accuracy(true_labels, cluster_labels):
    mapped_predictions = np.zeros_like(cluster_labels)
    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        mapped_predictions[mask] = mode(true_labels[mask], keepdims=False).mode
    return accuracy_score(true_labels, mapped_predictions)


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.25, random_state=42, stratify=digits.target
    )

    scaler = StandardScaler()
    pca = PCA(n_components=20, random_state=42)
    X_train_reduced = pca.fit_transform(scaler.fit_transform(X_train))
    X_test_reduced = pca.transform(scaler.transform(X_test))

    gmm = GaussianMixture(n_components=10, covariance_type="full", random_state=42)
    gmm.fit(X_train_reduced)

    train_clusters = gmm.predict(X_train_reduced)
    test_clusters = gmm.predict(X_test_reduced)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        X_test_reduced[:, 0],
        X_test_reduced[:, 1],
        c=test_clusters,
        cmap="tab10",
        alpha=0.75,
    )
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("Digit clusters from GMM")
    ax.legend(*scatter.legend_elements(num=10), title="Cluster", loc="best")
    save_plot(fig)

    print("PS-8: Gaussian Mixture Model with EM for Digits")
    print(f"Training cluster purity: {cluster_accuracy(y_train, train_clusters):.4f}")
    print(f"Test cluster purity: {cluster_accuracy(y_test, test_clusters):.4f}")
    print(f"Adjusted Rand Index: {adjusted_rand_score(y_test, test_clusters):.4f}")


if __name__ == "__main__":
    main()


# Practical 9 - PS-9: KNN Classification of Grayscale Shapes
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


IMAGE_SIZE = 20


def draw_circle():
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=float)
    center = IMAGE_SIZE // 2
    radius = IMAGE_SIZE // 4
    for row in range(IMAGE_SIZE):
        for col in range(IMAGE_SIZE):
            if (row - center) ** 2 + (col - center) ** 2 <= radius ** 2:
                image[row, col] = 1.0
    return image


def draw_square():
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=float)
    margin = IMAGE_SIZE // 4
    image[margin:-margin, margin:-margin] = 1.0
    return image


def draw_triangle():
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=float)
    apex = IMAGE_SIZE // 4
    base = IMAGE_SIZE - IMAGE_SIZE // 4
    center = IMAGE_SIZE // 2
    for row in range(apex, base):
        half_width = row - apex + 1
        left = max(center - half_width, 0)
        right = min(center + half_width, IMAGE_SIZE)
        image[row, left:right] = 1.0
    return image


def make_dataset(samples_per_class=120, random_state=42):
    rng = np.random.default_rng(random_state)
    templates = [draw_circle(), draw_square(), draw_triangle()]
    labels = [0, 1, 2]
    X = []
    y = []

    for label, template in zip(labels, templates):
        for _ in range(samples_per_class):
            noisy_image = template + rng.normal(0, 0.15, size=template.shape)
            noisy_image = np.clip(noisy_image, 0, 1)
            X.append(noisy_image.ravel())
            y.append(label)

    return np.array(X), np.array(y)


def evaluate_knn(X_train, X_test, y_train, y_test, k):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return predictions, accuracy_score(y_test, predictions)


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    X, y = make_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    predictions_k1, accuracy_k1 = evaluate_knn(X_train, X_test, y_train, y_test, k=1)
    _, accuracy_k5 = evaluate_knn(X_train, X_test, y_train, y_test, k=5)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    sample_titles = ["Circle", "Square", "Triangle"]
    for axis, image, title in zip(axes, [draw_circle(), draw_square(), draw_triangle()], sample_titles):
        axis.imshow(image, cmap="gray")
        axis.set_title(title)
        axis.axis("off")
    save_plot(fig)

    print("PS-9: KNN Classification of Grayscale Shapes")
    print(f"1-NN Accuracy: {accuracy_k1:.4f}")
    print(f"5-NN Accuracy: {accuracy_k5:.4f}")
    print("\nClassification report for 1-NN:")
    print(classification_report(y_test, predictions_k1, target_names=["circle", "square", "triangle"]))


if __name__ == "__main__":
    main()


# Practical 10 - PS-10: Iris Classification using Nearest Neighbor Rule
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def save_plot(fig):
    output_path = Path(__file__).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Graph saved to: {output_path}")


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )

    print("PS-10: Iris Classification using Nearest Neighbor Rule")
    best_k = None
    best_accuracy = -1.0
    k_values = []
    accuracies = []

    for k in [1, 3, 5, 7]:
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k)),
            ]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        k_values.append(k)
        accuracies.append(accuracy)
        print(f"K={k}, Accuracy={accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = k

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_values, accuracies, marker="o")
    ax.set_xlabel("K value")
    ax.set_ylabel("Accuracy")
    ax.set_title("Nearest Neighbor accuracy on Iris")
    ax.set_xticks(k_values)
    save_plot(fig)

    print(f"\nBest K: {best_k}")
    print(f"Best Accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()