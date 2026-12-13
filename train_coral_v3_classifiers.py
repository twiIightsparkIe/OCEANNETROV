
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import random
import json
import csv
import time
import copy

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# ============================================================
# OCEAN-NET — CORAL V3 CLASSIFIER EXPERIMENTS
# STEP 82.2.3
# ============================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/coral_classifier_v3"

PREPARATION = (
    ROOT / "runs/coral_classifier_preparation_v3"
)

OUTPUT = ROOT / "runs/coral_v3_classifiers"

YOLO_MODEL = (
    ROOT / "runs/coral_model_v2-3/weights/best.pt"
)

EXPECTED_YOLO_HASH = (
    "962fe01942cf01d657627cf37f48591a93"
    "c9e04b58393344848d1c68becbc330"
)

CLASSES = [
    "branching",
    "encrusting",
    "foliose",
    "massive",
    "mushroom",
    "submassive",
    "tabulate",
]

EXPECTED_TRAIN_COUNTS = [
    800, 539, 126, 494, 159, 158, 86
]

EXPECTED_VALID_COUNTS = [
    268, 181, 31, 152, 76, 51, 20
]

SEED = 42

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
PATIENCE = 10

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

EXPERIMENTS = {
    "V3B": {
        "weighted_loss": False,
        "description": "Standard EfficientNet-B0",
    },
    "V3C": {
        "weighted_loss": True,
        "description": "Class-balanced EfficientNet-B0",
    },
}


# ============================================================
# UTILITIES
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def state_hash(state):

    h = hashlib.sha256()

    for name, tensor in sorted(state.items()):

        h.update(name.encode())

        h.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    return h.hexdigest()


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )


def write_csv(path, rows):

    if not rows:
        return

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# DATASET VERIFICATION
# ============================================================

def verify_dataset():

    summary = json.loads(
        (
            PREPARATION
            / "preparation_summary.json"
        ).read_text()
    )

    if not summary["ready_for_training"]:
        raise RuntimeError(
            "Dataset is not ready for training"
        )

    if summary["classes"] != CLASSES:
        raise RuntimeError(
            "Class mapping mismatch"
        )

    if summary["cross_split_crop_hashes"] != 0:
        raise RuntimeError(
            "Cross-split crop duplicates detected"
        )

    if summary["cross_split_source_identifiers"] != 0:
        raise RuntimeError(
            "Cross-split source identifiers detected"
        )

    if sha256_file(YOLO_MODEL) != EXPECTED_YOLO_HASH:
        raise RuntimeError(
            "YOLO checkpoint integrity failure"
        )

    with open(
        PREPARATION / "crop_manifest.csv",
        encoding="utf-8",
    ) as f:

        manifest = list(csv.DictReader(f))

    snapshot = {}

    for row in manifest:

        # Historical test crops are not loaded.
        if row["split"] not in ["train", "valid"]:
            continue

        path = ROOT / row["crop_path"]

        actual_hash = sha256_file(path)

        if actual_hash != row["crop_sha256"]:
            raise RuntimeError(
                f"Crop integrity failure: {path}"
            )

        snapshot[str(path)] = actual_hash

    if len(snapshot) != 3141:
        raise RuntimeError(
            "Unexpected development crop count"
        )

    print("Development crop integrity: PASS")
    print("YOLO checkpoint integrity: PASS")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")

    return summary, snapshot


# ============================================================
# DATA LOADERS
# ============================================================

def create_loaders():

    train_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            antialias=True,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    valid_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            antialias=True,
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_data = datasets.ImageFolder(
        DATASET / "train",
        transform=train_transform,
    )

    valid_data = datasets.ImageFolder(
        DATASET / "valid",
        transform=valid_transform,
    )

    expected_mapping = {
        name: i
        for i, name in enumerate(CLASSES)
    }

    if train_data.class_to_idx != expected_mapping:
        raise RuntimeError(
            "Training class mapping mismatch"
        )

    if valid_data.class_to_idx != expected_mapping:
        raise RuntimeError(
            "Validation class mapping mismatch"
        )

    train_counts = Counter(train_data.targets)
    valid_counts = Counter(valid_data.targets)

    if [
        train_counts[i]
        for i in range(len(CLASSES))
    ] != EXPECTED_TRAIN_COUNTS:

        raise RuntimeError(
            "Training class counts mismatch"
        )

    if [
        valid_counts[i]
        for i in range(len(CLASSES))
    ] != EXPECTED_VALID_COUNTS:

        raise RuntimeError(
            "Validation class counts mismatch"
        )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    return train_loader, valid_loader


# ============================================================
# MODEL
# ============================================================

def create_model(pretrained=False):

    weights = (
        EfficientNet_B0_Weights.IMAGENET1K_V1
        if pretrained
        else None
    )

    model = efficientnet_b0(
        weights=weights
    )

    input_features = (
        model.classifier[1].in_features
    )

    model.classifier[1] = nn.Linear(
        input_features,
        len(CLASSES),
    )

    return model


def cpu_state_dict(model):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor
        in model.state_dict().items()
    }


# ============================================================
# TRAINING
# ============================================================

def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    total_loss = 0.0
    total_samples = 0
    total_correct = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(images)

        loss = criterion(
            logits, labels
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        optimizer.step()

        count = labels.size(0)

        total_loss += (
            loss.item() * count
        )

        total_samples += count

        total_correct += (
            logits.argmax(dim=1)
            == labels
        ).sum().item()

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def evaluate(model, loader, device):

    model.eval()

    # Use identical unweighted validation loss
    # for both experimental configurations.

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0

    targets = []
    predictions = []
    probabilities = []

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        loss = criterion(
            logits, labels
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss"
            )

        probs = torch.softmax(
            logits, dim=1
        )

        pred = probs.argmax(dim=1)

        count = labels.size(0)

        total_loss += (
            loss.item() * count
        )

        total_samples += count

        targets.extend(
            labels.cpu().tolist()
        )

        predictions.extend(
            pred.cpu().tolist()
        )

        probabilities.extend(
            probs.cpu().tolist()
        )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            targets,
            predictions,
            labels=list(range(len(CLASSES))),
            average=None,
            zero_division=0,
        )
    )

    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": float(
            accuracy_score(
                targets, predictions
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                targets, predictions
            )
        ),
        "macro_precision": float(
            precision.mean()
        ),
        "macro_recall": float(
            recall.mean()
        ),
        "macro_f1": float(
            f1.mean()
        ),
    }

    class_results = []

    for i, name in enumerate(CLASSES):

        class_results.append({
            "class": name,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        })

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(len(CLASSES))),
    )

    return (
        metrics,
        class_results,
        matrix,
        targets,
        predictions,
        probabilities,
    )


# ============================================================
# VISUALIZATION
# ============================================================

def save_confusion_matrix(
    matrix,
    destination,
    title,
):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    im = ax.imshow(
        matrix,
        cmap="Blues",
    )

    ax.set_xticks(
        range(len(CLASSES)),
        CLASSES,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        range(len(CLASSES)),
        CLASSES,
    )

    ax.set_xlabel("Predicted morphology")
    ax.set_ylabel("Ground truth morphology")
    ax.set_title(title)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                ),
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=200,
    )

    plt.close(fig)


def save_training_curves(
    history,
    destination,
):

    epochs = [
        row["epoch"]
        for row in history
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4),
    )

    axes[0].plot(
        epochs,
        [
            row["train_accuracy"]
            for row in history
        ],
        label="Training accuracy",
    )

    axes[0].plot(
        epochs,
        [
            row["val_accuracy"]
            for row in history
        ],
        label="Validation accuracy",
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        epochs,
        [
            row["val_macro_f1"]
            for row in history
        ],
        label="Macro F1",
    )

    axes[1].plot(
        epochs,
        [
            row["val_balanced_accuracy"]
            for row in history
        ],
        label="Balanced accuracy",
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation score")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=200,
    )

    plt.close(fig)


# ============================================================
# CONTROLLED EXPERIMENT
# ============================================================

def run_experiment(
    name,
    initial_state,
    initial_hash,
    class_weights,
    device,
    pilot=False,
):

    settings = EXPERIMENTS[name]

    output = OUTPUT / name
    output.mkdir()

    set_seed(SEED)

    train_loader, valid_loader = (
        create_loaders()
    )

    model = create_model(
        pretrained=False
    )

    model.load_state_dict(
        initial_state,
        strict=True,
    )

    if state_hash(
        model.state_dict()
    ) != initial_hash:

        raise RuntimeError(
            "Initial model identity failure"
        )

    model = model.to(device)

    # Reset seed after model construction
    # to align stochastic training operations.

    set_seed(SEED)

    if settings["weighted_loss"]:

        weights = torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        )

        criterion = nn.CrossEntropyLoss(
            weight=weights
        )

    else:

        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    max_epochs = 2 if pilot else EPOCHS

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    config = {
        "system": "OCEAN-NET",
        "experiment": name,
        "architecture": "EfficientNet-B0",
        "classes": CLASSES,
        "pretrained_weights": "IMAGENET1K_V1",
        "weighted_loss": settings["weighted_loss"],
        "class_weights": (
            class_weights
            if settings["weighted_loss"]
            else None
        ),
        "seed": SEED,
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "max_epochs": max_epochs,
        "patience": PATIENCE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "normalization_mean": MEAN,
        "normalization_std": STD,
        "resize_policy": "direct_resize_224",
        "context_padding_per_side": 0.10,
        "checkpoint_selection": "maximum_val_macro_f1",
        "initial_weights_hash": initial_hash,
        "parameters": parameters,
        "device": device,
        "pilot": pilot,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
        "source_session_independence_verified": False,
    }

    write_json(
        output / "training_config.json",
        config,
    )

    print("\n" + "=" * 70)
    print(f"EXPERIMENT {name}")
    print(settings["description"])
    print("=" * 70)

    print("Parameters:", parameters)
    print("Training crops:", len(train_loader.dataset))
    print("Validation crops:", len(valid_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Weighted loss:", settings["weighted_loss"])
    print("Initial model identity: PASS")

    history = []

    best_f1 = -1.0
    best_epoch = 0
    best_val_loss = float("inf")

    best_state = None

    patience_counter = 0
    optimizer_steps = 0

    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        optimizer_steps += len(
            train_loader
        )

        val_metrics = evaluate(
            model,
            valid_loader,
            device,
        )[0]

        elapsed = (
            time.perf_counter()
            - epoch_start
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": (
                val_metrics["balanced_accuracy"]
            ),
            "val_macro_precision": (
                val_metrics["macro_precision"]
            ),
            "val_macro_recall": (
                val_metrics["macro_recall"]
            ),
            "val_macro_f1": (
                val_metrics["macro_f1"]
            ),
            "epoch_seconds": elapsed,
            "optimizer_steps": optimizer_steps,
        }

        history.append(row)

        f1 = val_metrics["macro_f1"]

        improved = (
            f1 > best_f1
            or (
                f1 == best_f1
                and val_metrics["loss"] < best_val_loss
            )
        )

        if improved:

            best_f1 = f1
            best_epoch = epoch
            best_val_loss = val_metrics["loss"]

            best_state = cpu_state_dict(
                model
            )

            torch.save(
                best_state,
                output / "best.pt",
            )

            patience_counter = 0

            marker = "BEST"

        else:

            patience_counter += 1

            marker = (
                f"patience={patience_counter}"
            )

        torch.save(
            cpu_state_dict(model),
            output / "last.pt",
        )

        write_csv(
            output / "history.csv",
            history,
        )

        print(
            f"[{name}] "
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"Train Acc={train_metrics['accuracy']:.4f} | "
            f"Val Acc={val_metrics['accuracy']:.4f} | "
            f"Macro F1={f1:.4f} | "
            f"Bal Acc={val_metrics['balanced_accuracy']:.4f} | "
            f"{elapsed:.1f}s | {marker}",
            flush=True,
        )

        if patience_counter >= PATIENCE:

            print("Early stopping triggered")
            break

    training_minutes = (
        time.perf_counter() - start
    ) / 60

    # ========================================================
    # RE-EVALUATE BEST CHECKPOINT
    # ========================================================

    model.load_state_dict(
        best_state,
        strict=True,
    )

    (
        metrics,
        class_results,
        matrix,
        targets,
        predictions,
        probabilities,
    ) = evaluate(
        model,
        valid_loader,
        device,
    )

    write_csv(
        output / "per_class_metrics.csv",
        class_results,
    )

    np.savetxt(
        output / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
    )

    save_confusion_matrix(
        matrix,
        output / "confusion_matrix.png",
        f"OCEAN-NET {name} — Validation",
    )

    save_training_curves(
        history,
        output / "training_curves.png",
    )

    prediction_rows = []

    for i, (path, label) in enumerate(
        valid_loader.dataset.samples
    ):

        pred = predictions[i]

        row = {
            "image": str(
                Path(path).relative_to(ROOT)
            ),
            "ground_truth": CLASSES[targets[i]],
            "prediction": CLASSES[pred],
            "confidence": probabilities[i][pred],
            "correct": pred == targets[i],
        }

        for j, name_cls in enumerate(CLASSES):

            row[f"prob_{name_cls}"] = (
                probabilities[i][j]
            )

        prediction_rows.append(row)

    write_csv(
        output / "validation_predictions.csv",
        prediction_rows,
    )

    summary = {
        "experiment": name,
        "weighted_loss": settings["weighted_loss"],
        "parameters": parameters,
        "training_crops": len(train_loader.dataset),
        "validation_crops": len(valid_loader.dataset),
        "best_epoch": best_epoch,
        "completed_epochs": len(history),
        "optimizer_steps": optimizer_steps,
        "best_epoch_optimizer_steps": (
            best_epoch * len(train_loader)
        ),
        "val_loss": metrics["loss"],
        "val_accuracy": metrics["accuracy"],
        "val_balanced_accuracy": (
            metrics["balanced_accuracy"]
        ),
        "val_macro_precision": (
            metrics["macro_precision"]
        ),
        "val_macro_recall": metrics["macro_recall"],
        "val_macro_f1": metrics["macro_f1"],
        "training_minutes": training_minutes,
        "initial_weights_hash": initial_hash,
        "best_weights_sha256": sha256_file(
            output / "best.pt"
        ),
        "pilot": pilot,
        "historical_test_loaded": False,
        "external_lini_loaded": False,
    }

    write_json(
        output / "experiment_summary.json",
        summary,
    )

    print("\n--- BEST CHECKPOINT ---")

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    print("\n--- PER-CLASS VALIDATION ---")

    for row in class_results:

        print(
            f"{row['class']:15s} | "
            f"P={row['precision']:.4f} | "
            f"R={row['recall']:.4f} | "
            f"F1={row['f1']:.4f} | "
            f"N={row['support']}"
        )

    del model
    del optimizer

    if device == "mps":
        torch.mps.empty_cache()

    elif device == "cuda":
        torch.cuda.empty_cache()

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    global OUTPUT

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    if args.pilot:

        OUTPUT = (
            ROOT / "runs/coral_v3_classifiers_pilot"
        )

    print("=" * 70)
    print("OCEAN-NET — CORAL V3 CLASSIFIER TRAINING")
    print("=" * 70)

    if OUTPUT.exists():

        raise FileExistsError(
            "Output already exists. "
            "Existing results will not be overwritten."
        )

    device = get_device()

    print("Device:", device)
    print("Pilot mode:", args.pilot)

    summary, snapshot = verify_dataset()

    class_weights = [
        summary["class_weights"][name]
        for name in CLASSES
    ]

    print("\n--- CLASS WEIGHTS ---")

    for name, weight in zip(
        CLASSES,
        class_weights,
    ):

        print(f"{name:15s}: {weight:.6f}")

    # ========================================================
    # COMMON INITIALIZATION
    # ========================================================

    set_seed(SEED)

    print("\nLoading ImageNet pretrained weights...")

    initial_model = create_model(
        pretrained=True
    )

    initial_state = cpu_state_dict(
        initial_model
    )

    initial_hash = state_hash(
        initial_state
    )

    del initial_model

    OUTPUT.mkdir(parents=True)

    torch.save(
        initial_state,
        OUTPUT / "initial.pt",
    )

    print(
        "Common initial weights hash:",
        initial_hash,
    )

    # ========================================================
    # RUN BOTH EXPERIMENTS
    # ========================================================

    results = []

    for name in ["V3B", "V3C"]:

        result = run_experiment(
            name,
            initial_state,
            initial_hash,
            class_weights,
            device,
            pilot=args.pilot,
        )

        results.append(result)

    # ========================================================
    # FINAL INTEGRITY CHECKS
    # ========================================================

    for path, expected_hash in snapshot.items():

        if sha256_file(
            Path(path)
        ) != expected_hash:

            raise RuntimeError(
                f"Development crop modified: {path}"
            )

    if sha256_file(
        YOLO_MODEL
    ) != EXPECTED_YOLO_HASH:

        raise RuntimeError(
            "Original YOLO checkpoint modified"
        )

    if len({
        row["initial_weights_hash"]
        for row in results
    }) != 1:

        raise RuntimeError(
            "Initial model identity mismatch"
        )

    write_csv(
        OUTPUT / "experiment_comparison.csv",
        results,
    )

    print("\n" + "=" * 70)
    print("FINAL CLASSIFIER COMPARISON")
    print("=" * 70)

    for row in results:

        print(
            f"{row['experiment']} | "
            f"Acc={row['val_accuracy']:.4f} | "
            f"Bal Acc={row['val_balanced_accuracy']:.4f} | "
            f"Macro F1={row['val_macro_f1']:.4f} | "
            f"Best epoch={row['best_epoch']} | "
            f"Time={row['training_minutes']:.2f} min"
        )

    print("\n--- INTEGRITY SUMMARY ---")
    print("Common initial weights: PASS")
    print("Development crop integrity: PASS")
    print("YOLO checkpoint integrity: PASS")
    print("YOLO retraining: NO")
    print("Historical test loaded: NO")
    print("External LINI loaded: NO")
    print("Manual annotation: NO")

    write_json(
        OUTPUT / "completion_receipt.json",
        {
            "system": "OCEAN-NET",
            "pilot": args.pilot,
            "experiments": ["V3B", "V3C"],
            "common_initial_weights": "PASS",
            "development_crop_integrity": "PASS",
            "yolo_checkpoint_integrity": "PASS",
            "historical_test_loaded": False,
            "external_lini_loaded": False,
            "manual_annotation": False,
            "completed": True,
        },
    )

    print(
        "\nResults saved to:",
        OUTPUT.relative_to(ROOT),
    )

    print("\nTRAINING COMPLETED")


if __name__ == "__main__":
    main()
