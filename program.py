"""
X-Ray Fracture Classification
Neural Network From Scratch using NumPy.

Expected dataset structure:
dataset/
    fractured/
        image1.jpg
    not fractured/
        image2.jpg

Or provide a ZIP archive containing those class folders.
"""

import argparse
import hashlib
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. CONFIGURATION
# ============================================================

IMG_SIZE = 64
SEED = 42

LABELS = {
    "not fractured": 0,
    "fractured": 1,
}

LABEL_NAMES = {
    0: "Not Fractured",
    1: "Fractured",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 32


# ============================================================
# 2. DATASET PREPROCESSING
# ============================================================

def preprocess_image(source):
    """Convert an image to grayscale, pad to 64x64, and normalize."""
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        image = ImageOps.pad(
            image,
            (IMG_SIZE, IMG_SIZE),
            method=Image.Resampling.BILINEAR,
            color=0,
        )
        return np.asarray(image, dtype=np.float32).reshape(-1) / 255.0


def original_name(name):
    """Remove a trailing rotated suffix to group named image variants."""
    stem = Path(name).stem.lower()
    return re.sub(r"(?:[-_ ]rotated\d*)+$", "", stem)


def dataset_entries(source):
    """Yield (path/name, raw image bytes) from a ZIP or a directory."""
    source = Path(source)

    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                path = Path(name)
                label_folder = path.parent.name.lower()

                if path.suffix.lower() in IMAGE_EXTENSIONS and label_folder in LABELS:
                    yield name, archive.read(name)

    elif source.is_dir():
        for path in sorted(source.rglob("*")):
            label_folder = path.parent.name.lower()

            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and label_folder in LABELS:
                yield str(path), path.read_bytes()

    else:
        raise FileNotFoundError(f"Dataset source not found: {source}")


def load_dataset(source):
    """
    Load and preprocess images.
    Exact duplicate files are detected by SHA-256.
    Identical files with conflicting labels are excluded.
    Explicitly named rotated variants are kept in the same group.
    """
    records = {}
    conflicts = set()
    corrupt = 0
    duplicates = 0

    # Union-Find for grouping duplicate and filename-related images.
    parent = {}

    def find(item):
        parent.setdefault(item, item)

        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]

        return item

    def union(a, b):
        parent[find(a)] = find(b)

    for name, raw in dataset_entries(source):
        label_folder = Path(name).parent.name.lower()
        label = LABELS[label_folder]

        digest = hashlib.sha256(raw).hexdigest()
        group = (label, original_name(name))

        if digest in records:
            duplicates += 1
            old_label, _, old_group = records[digest]
            union(group, old_group)

            if old_label != label:
                conflicts.add(digest)

            continue

        try:
            vector = preprocess_image(io.BytesIO(raw))

        except (OSError, ValueError, SyntaxError):
            corrupt += 1
            continue

        records[digest] = (label, vector, group)
        find(group)

    # Exclude every group containing an exact duplicate with conflicting labels.
    bad_groups = {find(records[digest][2]) for digest in conflicts}

    X, y, groups = [], [], []
    group_ids = {}

    for label, vector, group in records.values():
        group_root = find(group)

        if group_root in bad_groups:
            continue

        X.append(vector)
        y.append(label)
        groups.append(group_ids.setdefault(group_root, len(group_ids)))

    if not X:
        raise ValueError(
            "No valid images found. Check that the dataset has "
            "'fractured' and 'not fractured' class folders."
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1, 1)
    groups = np.asarray(groups)

    if len(np.unique(y)) != 2:
        raise ValueError("The dataset must contain both classes.")

    print("\n========== DATA CLEANING ==========")
    print("Valid images:", len(X))
    print("Corrupt images:", corrupt)
    print("Duplicate valid entries:", duplicates)
    print("Conflicting hashes:", len(conflicts))
    print("Excluded unique images:", len(records) - len(X))

    return X, y, groups


# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_dataset(X, y, groups):
    """
    Create approximately 70% train, 15% validation, 15% test.
    Groups are kept together to reduce data leakage.
    """
    labels = y.ravel()

    if len(np.unique(groups)) < 7:
        raise ValueError(
            "At least 7 distinct image groups are required for "
            "the 7-fold group-aware split. Check the dataset/grouping."
        )

    splitter = StratifiedGroupKFold(
        n_splits=7,
        shuffle=True,
        random_state=SEED,
    )

    folds = [
        test_indices
        for _, test_indices in splitter.split(X, labels, groups)
    ]

    def fold_score(indices):
        size_error = abs(len(indices) / len(X) - 0.15)
        class_error = abs(labels[indices].mean() - labels.mean())
        return size_error + class_error

    ordered_folds = sorted(
        range(7),
        key=lambda i: fold_score(folds[i])
    )

    val_indices = folds[ordered_folds[0]].copy()
    test_indices = folds[ordered_folds[1]].copy()

    train_indices = np.concatenate(
        [folds[i] for i in ordered_folds[2:]]
    )

    rng = np.random.default_rng(SEED)

    for indices in (train_indices, val_indices, test_indices):
        rng.shuffle(indices)

    # Confirm that no group appears in more than one split.
    train_groups = set(groups[train_indices])
    val_groups = set(groups[val_indices])
    test_groups = set(groups[test_indices])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    result = {}

    print("\n========== DATA SPLITTING ==========")

    for name, indices in (
        ("train", train_indices),
        ("val", val_indices),
        ("test", test_indices),
    ):
        result[f"X_{name}"] = X[indices]
        result[f"y_{name}"] = y[indices]

        counts = np.bincount(labels[indices], minlength=2)

        print(
            f"{name}: {X[indices].shape}, "
            f"Not Fractured={counts[0]}, Fractured={counts[1]}"
        )

    return result


# ============================================================
# 4. ACTIVATION FUNCTIONS
# ============================================================

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(activation):
    return activation * (1.0 - activation)


def relu(x):
    return np.maximum(0, x)


def relu_derivative(z):
    return (z > 0).astype(np.float32)


def softmax(x):
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(shifted)

    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


# ============================================================
# 5. NEURAL NETWORK FROM SCRATCH
# ============================================================

class NeuralNetwork:

    def __init__(
        self,
        input_size,
        hidden_sizes,
        output_size=2,
        activation="relu",
        seed=SEED
    ):

        self.activation = activation.lower()

        if self.activation not in ("relu", "sigmoid"):
            raise ValueError(
                "Activation must be 'relu' or 'sigmoid'."
            )

        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError(
                "Enter at least one hidden layer with positive neurons."
            )

        if output_size != 2:
            raise ValueError(
                "This project is configured for two classes."
            )

        self.layers = [input_size] + list(hidden_sizes) + [output_size]

        self.W = []
        self.b = []

        rng = np.random.default_rng(seed)

        for layer_index in range(len(self.layers) - 1):

            fan_in = self.layers[layer_index]
            fan_out = self.layers[layer_index + 1]

            # He initialization for ReLU hidden layers; Xavier otherwise.
            if (
                self.activation == "relu"
                and layer_index < len(self.layers) - 2
            ):
                scale = np.sqrt(2.0 / fan_in)

            else:
                scale = np.sqrt(1.0 / fan_in)

            weights = (
                rng.standard_normal((fan_in, fan_out)) * scale
            )

            biases = np.zeros(
                (1, fan_out),
                dtype=np.float32
            )

            self.W.append(weights.astype(np.float32))
            self.b.append(biases)

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
        }

    # --------------------------------------------------------
    # Forward propagation
    # --------------------------------------------------------

    def forward(self, X):

        activations = [X]
        weighted_inputs = []

        for layer_index in range(len(self.W)):

            z = (
                activations[-1] @ self.W[layer_index]
                + self.b[layer_index]
            )

            weighted_inputs.append(z)

            if layer_index == len(self.W) - 1:
                a = softmax(z)

            elif self.activation == "relu":
                a = relu(z)

            else:
                a = sigmoid(z)

            activations.append(a)

        cache = {
            "A": activations,
            "Z": weighted_inputs
        }

        return activations[-1], cache

    # --------------------------------------------------------
    # Categorical cross-entropy loss
    # --------------------------------------------------------

    def compute_loss(self, y, probabilities):

        y = np.asarray(y).reshape(-1).astype(int)

        y_one_hot = np.eye(
            self.layers[-1],
            dtype=np.float32
        )[y]

        probabilities = np.clip(
            probabilities,
            1e-12,
            1.0
        )

        return float(
            -np.mean(
                np.sum(
                    y_one_hot * np.log(probabilities),
                    axis=1
                )
            )
        )

    # --------------------------------------------------------
    # Backpropagation
    # --------------------------------------------------------

    def backward(self, y, cache):

        y = np.asarray(y).reshape(-1).astype(int)

        sample_count = len(y)

        y_one_hot = np.eye(
            self.layers[-1],
            dtype=np.float32
        )[y]

        activations = cache["A"]
        weighted_inputs = cache["Z"]

        layer_count = len(self.W)

        grad_W = [None] * layer_count
        grad_b = [None] * layer_count

        # Softmax + categorical cross-entropy derivative.
        dZ = (
            activations[-1] - y_one_hot
        ) / sample_count

        for layer_index in reversed(range(layer_count)):

            grad_W[layer_index] = (
                activations[layer_index].T @ dZ
            )

            grad_b[layer_index] = np.sum(
                dZ,
                axis=0,
                keepdims=True
            )

            if layer_index > 0:

                dA = dZ @ self.W[layer_index].T

                if self.activation == "relu":

                    dZ = (
                        dA
                        * relu_derivative(
                            weighted_inputs[layer_index - 1]
                        )
                    )

                else:

                    dZ = (
                        dA
                        * sigmoid_derivative(
                            activations[layer_index]
                        )
                    )

        return grad_W, grad_b

    # --------------------------------------------------------
    # Update weights and biases
    # --------------------------------------------------------

    def update_parameters(
        self,
        grad_W,
        grad_b,
        learning_rate
    ):

        for layer_index in range(len(self.W)):

            self.W[layer_index] -= (
                learning_rate * grad_W[layer_index]
            )

            self.b[layer_index] -= (
                learning_rate * grad_b[layer_index]
            )

    # --------------------------------------------------------
    # Prediction probabilities
    # --------------------------------------------------------

    def predict_proba(self, X):

        X = np.asarray(X, dtype=np.float32)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != self.layers[0]:

            raise ValueError(
                f"Expected input shape (n, {self.layers[0]}), "
                f"received {X.shape}."
            )

        probabilities, _ = self.forward(X)

        return probabilities

    # --------------------------------------------------------
    # Prediction: print the predicted class
    # --------------------------------------------------------

    def predict(self, X):

        probabilities = self.predict_proba(X)

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        for prediction in predictions:

            print(
                "Predicted Class:",
                LABEL_NAMES[int(prediction)]
            )

        return predictions

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    def evaluate(self, X, y):

        probabilities = self.predict_proba(X)

        loss = self.compute_loss(
            y,
            probabilities
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        actual = np.asarray(y).reshape(-1).astype(int)

        accuracy = float(
            np.mean(predictions == actual)
        )

        return loss, accuracy

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=DEFAULT_EPOCHS,
        learning_rate=DEFAULT_LEARNING_RATE,
        batch_size=DEFAULT_BATCH_SIZE
    ):

        if epochs <= 0 or learning_rate <= 0 or batch_size <= 0:

            raise ValueError(
                "Epochs, learning rate, and batch size must be positive."
            )

        y_train = np.asarray(y_train).reshape(-1).astype(int)
        y_val = np.asarray(y_val).reshape(-1).astype(int)

        rng = np.random.default_rng(SEED)

        for epoch in range(epochs):

            shuffled_indices = rng.permutation(
                len(X_train)
            )

            X_shuffled = X_train[shuffled_indices]
            y_shuffled = y_train[shuffled_indices]

            for start in range(0, len(X_train), batch_size):

                end = start + batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                _, cache = self.forward(X_batch)

                grad_W, grad_b = self.backward(
                    y_batch,
                    cache
                )

                self.update_parameters(
                    grad_W,
                    grad_b,
                    learning_rate
                )

            train_loss, train_accuracy = self.evaluate(
                X_train,
                y_train
            )

            val_loss, val_accuracy = self.evaluate(
                X_val,
                y_val
            )

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            self.history["train_accuracy"].append(train_accuracy)
            self.history["val_accuracy"].append(val_accuracy)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Accuracy: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Accuracy: {val_accuracy:.4f}"
            )

        return self.history


# ============================================================
# 6. TEST METRICS
# ============================================================

def classification_metrics(y_true, y_pred):

    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)

    confusion = np.zeros(
        (2, 2),
        dtype=int
    )

    for actual, predicted in zip(y_true, y_pred):
        confusion[actual, predicted] += 1

    tn, fp = confusion[0]
    fn, tp = confusion[1]

    accuracy = (
        (tp + tn) / max(len(y_true), 1)
    )

    precision = (
        tp / max(tp + fp, 1)
    )

    recall = (
        tp / max(tp + fn, 1)
    )

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    print("\n========== TEST METRICS ==========")

    print("Confusion Matrix:")
    print(confusion)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")


# ============================================================
# 7. PREDICT A NEW IMAGE + PLOT
# ============================================================

def predict_image(model, image_path):
    

    """Predict an X-ray image and plot the image with class probabilities."""

    # Keep the original image for display.
    with Image.open(image_path) as image:

        original_image = (
            ImageOps.exif_transpose(image).convert("L")
        )

    # Apply the same preprocessing used during training.
    image_vector = preprocess_image(image_path)

    # Predict class probabilities.
    probabilities = model.predict_proba(image_vector)[0]

    predicted_class = int(
        np.argmax(probabilities)
    )

    class_name = LABEL_NAMES[predicted_class]

    confidence = (
        probabilities[predicted_class] * 100
    )

    print("\n========== IMAGE PREDICTION ==========")

    print("Predicted Class:", class_name)

    print(
        f"Not Fractured Probability: "
        f"{probabilities[0] * 100:.2f}%"
    )

    print(
        f"Fractured Probability: "
        f"{probabilities[1] * 100:.2f}%"
    )

    # Plot the X-ray and the predicted probabilities.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    axes[0].imshow(
        original_image,
        cmap="gray"
    )

    axes[0].set_title(
        f"Prediction: {class_name}\n"
        f"Confidence: {confidence:.2f}%"
    )

    axes[0].axis("off")

    axes[1].bar(
        ["Not Fractured", "Fractured"],
        probabilities * 100
    )

    axes[1].set_title(
        "Prediction Probabilities"
    )

    axes[1].set_ylabel(
        "Probability (%)"
    )

    axes[1].set_ylim(0, 100)

    plt.tight_layout()
    plt.show()

    return predicted_class


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train a NumPy neural network "
            "for X-ray fracture classification."
        )
    )

    parser.add_argument(
        "source",
        nargs="?",
        default="archive.zip",
        help="ZIP archive or extracted dataset directory."
    )

    parser.add_argument(
        "--output",
        default="processed_data.npz",
        help="Where to save the preprocessed dataset."
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Prepare dataset
    # --------------------------------------------------------

    print("Loading and preprocessing dataset...")

    X, y, groups = load_dataset(
        args.source
    )

    data = split_dataset(
        X,
        y,
        groups
    )

    np.savez_compressed(
        args.output,
        **data
    )

    print(
        "\nProcessed dataset saved to:",
        args.output
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    # --------------------------------------------------------
    # Required user inputs from the assignment
    # --------------------------------------------------------

    print("\n========== NETWORK CONFIGURATION ==========")

    num_hidden_layers = int(
        input("Enter number of hidden layers: ")
    )

    if num_hidden_layers < 1:

        raise ValueError(
            "Number of hidden layers must be at least 1."
        )

    hidden_sizes = []

    for layer_number in range(
        1,
        num_hidden_layers + 1
    ):

        neurons = int(
            input(
                f"Enter neurons in hidden layer {layer_number}: "
            )
        )

        if neurons < 1:

            raise ValueError(
                "Number of neurons must be at least 1."
            )

        hidden_sizes.append(neurons)

    activation = input(
        "Choose activation (sigmoid / relu): "
    ).strip().lower()

    while activation not in ("sigmoid", "relu"):

        print(
            "Invalid choice. Please enter sigmoid or relu."
        )

        activation = input(
            "Choose activation (sigmoid / relu): "
        ).strip().lower()

    # --------------------------------------------------------
    # Create and train model
    # --------------------------------------------------------

    model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_sizes=hidden_sizes,
        output_size=2,
        activation=activation
    )

    print(
        "\nNetwork architecture:",
        model.layers
    )

    print("\n========== TRAINING ==========")

    model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=DEFAULT_EPOCHS,
        learning_rate=DEFAULT_LEARNING_RATE,
        batch_size=DEFAULT_BATCH_SIZE
    )

    # --------------------------------------------------------
    # Test set evaluation
    # --------------------------------------------------------

    print("\n========== TESTING ==========")

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test
    )

    print(
        f"Test Loss: {test_loss:.4f}"
    )

    print(
        f"Test Accuracy: {test_accuracy * 100:.2f}%"
    )

    test_predictions = model.predict(
        X_test
    )

    classification_metrics(
        y_test,
        test_predictions
    )

    # --------------------------------------------------------
    # One test sample prediction
    # --------------------------------------------------------

    print("\n========== ONE TEST SAMPLE ==========")

    sample_index = np.random.randint(0, len(X_test))

    test_sample = X_test[sample_index]

    predicted_class = int(
        model.predict(test_sample)[0]
    )

    actual_class = int(
        y_test[sample_index, 0]
    )

    print(
        "Actual Class:",
        LABEL_NAMES[actual_class]
    )

    print(
        "Correct Prediction:",
        predicted_class == actual_class
    )

    probabilities = model.predict_proba(
        test_sample
    )[0]

    print(
        f"Not Fractured Probability: "
        f"{probabilities[0] * 100:.2f}%"
    )

    print(
        f"Fractured Probability: "
        f"{probabilities[1] * 100:.2f}%"
    )

    # Display the selected test sample after training.
    sample_image = X_test[sample_index].reshape(IMG_SIZE, IMG_SIZE)
    plt.figure(figsize=(5, 5))
    plt.imshow(sample_image, cmap="gray")
    plt.title(
        f"Predicted: {LABEL_NAMES[predicted_class]}\n"
        f"Actual: {LABEL_NAMES[actual_class]}\n"
        f"Confidence: {probabilities[predicted_class] * 100:.2f}%"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Optional: predict an additional image and plot it
    # --------------------------------------------------------

    image_path = input(
        "\nEnter another X-ray image path to predict, "
        "or press Enter to skip: "
    ).strip()

    if image_path:

        predict_image(
            model,
            image_path
        )

if __name__ == "__main__":
    main()