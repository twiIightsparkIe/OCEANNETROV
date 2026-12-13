
from pathlib import Path
import argparse
import hashlib
import json
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

import segmentation_models_pytorch as smp


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET_ROOT = (
    ROOT / "dataset/seagrass_experiments_v4"
)

RUNS_ROOT = ROOT / "runs"

CONFIG_PATH = (
    DATASET_ROOT / "experiment_config.json"
)

with open(CONFIG_PATH) as file:
    CONFIG = json.load(file)

SEED = CONFIG["seed"]
IMAGE_SIZE = CONFIG["input_size"]
BATCH_SIZE = CONFIG["batch_size"]
EPOCHS = CONFIG["epochs"]
PATIENCE = CONFIG["patience"]
LEARNING_RATE = CONFIG["learning_rate"]
WEIGHT_DECAY = CONFIG["weight_decay"]

THRESHOLD = 0.5

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

EXPERIMENTS = {
    "V2_R": {
        "train_count": 34,
        "valid_count": 8,
        "description": "Original annotation baseline"
    },
    "V4A": {
        "train_count": 34,
        "valid_count": 8,
        "description": "Revised annotation model"
    },
    "V4B": {
        "train_count": 52,
        "valid_count": 8,
        "description": "Revised and expanded model"
    }
}


# ==================================================
# DEVICE
# ==================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if DEVICE.type == "mps":
        torch.mps.manual_seed(seed)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def synchronize():

    if DEVICE.type == "mps":
        torch.mps.synchronize()

    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ==================================================
# DATASET
# ==================================================

class SeagrassDataset(Dataset):

    def __init__(
        self,
        directory,
        augment=False
    ):

        self.directory = Path(directory)
        self.augment = augment

        self.images = sorted([
            p for p in
            (self.directory / "images").iterdir()
            if p.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".webp"
            }
        ])

        if not self.images:
            raise RuntimeError(
                f"No images: {directory}"
            )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]
        stem = image_path.stem

        mask_path = (
            self.directory
            / "seagrass_masks"
            / f"{stem}.png"
        )

        roi_path = (
            self.directory
            / "roi_masks"
            / f"{stem}.png"
        )

        image = cv2.imread(
            str(image_path)
        )

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        roi = cv2.imread(
            str(roi_path),
            cv2.IMREAD_GRAYSCALE
        )

        if (
            image is None
            or mask is None
            or roi is None
        ):
            raise RuntimeError(
                f"Unreadable sample: {image_path.name}"
            )

        if image.shape[:2] != mask.shape:
            raise RuntimeError(
                "Image-mask dimension mismatch"
            )

        if mask.shape != roi.shape:
            raise RuntimeError(
                "Mask-ROI dimension mismatch"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        roi = cv2.resize(
            roi,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        # ------------------------------------------
        # TRAINING AUGMENTATION
        # ------------------------------------------

        if self.augment:

            if random.random() < 0.5:

                image = np.fliplr(image)
                mask = np.fliplr(mask)
                roi = np.fliplr(roi)

            if random.random() < 0.5:

                image = np.flipud(image)
                mask = np.flipud(mask)
                roi = np.flipud(roi)

            if random.random() < 0.5:

                brightness = random.uniform(
                    0.8, 1.2
                )

                image = np.clip(
                    image.astype(np.float32)
                    * brightness,
                    0,
                    255
                ).astype(np.uint8)

        # ------------------------------------------
        # NORMALIZATION
        # ------------------------------------------

        image = (
            image.astype(np.float32) / 255.0
        )

        image = (image - MEAN) / STD

        mask = (mask > 0).astype(np.float32)
        roi = (roi > 0).astype(np.float32)

        mask = mask * roi

        if roi.sum() == 0:
            raise RuntimeError(
                f"Empty resized ROI: {image_path.name}"
            )

        image = np.ascontiguousarray(
            image.transpose(2, 0, 1)
        )

        mask = np.ascontiguousarray(
            mask[None, :, :]
        )

        roi = np.ascontiguousarray(
            roi[None, :, :]
        )

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask),
            torch.from_numpy(roi),
            image_path.name
        )


# ==================================================
# ROI-MASKED BCE + DICE LOSS
# ==================================================

class ROIMaskedBCEDiceLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.eps = 1e-6

    def forward(
        self,
        logits,
        targets,
        roi
    ):

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        masked_bce = (
            (bce * roi).sum()
            / roi.sum().clamp_min(self.eps)
        )

        probabilities = (
            torch.sigmoid(logits) * roi
        )

        targets = targets * roi

        intersection = (
            probabilities * targets
        ).sum()

        dice = (
            2.0 * intersection + self.eps
        ) / (
            probabilities.sum()
            + targets.sum()
            + self.eps
        )

        dice_loss = 1.0 - dice

        return masked_bce + dice_loss


# ==================================================
# FREEZE ENCODER BATCH NORMALIZATION STATISTICS
# ==================================================

def freeze_encoder_batchnorm(model):

    for module in model.encoder.modules():

        if isinstance(
            module,
            nn.BatchNorm2d
        ):

            module.eval()


# ==================================================
# VALIDATION METRICS
# ==================================================

def calculate_metrics(
    logits,
    targets,
    roi
):

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities > THRESHOLD
    )

    targets = targets > 0.5
    roi = roi > 0.5

    predictions = predictions & roi
    targets = targets & roi

    records = []

    for i in range(predictions.shape[0]):

        pred = predictions[i]
        gt = targets[i]
        region = roi[i]

        tp = int((pred & gt).sum().item())

        fp = int(
            (pred & ~gt & region).sum().item()
        )

        fn = int(
            (~pred & gt & region).sum().item()
        )

        roi_pixels = int(
            region.sum().item()
        )

        gt_pixels = int(
            gt.sum().item()
        )

        pred_pixels = int(
            pred.sum().item()
        )

        gt_coverage = (
            100.0 * gt_pixels / roi_pixels
        )

        pred_coverage = (
            100.0 * pred_pixels / roi_pixels
        )

        error = (
            pred_coverage - gt_coverage
        )

        union = tp + fp + fn

        iou = (
            tp / union
            if union > 0
            else np.nan
        )

        dice_denominator = (
            2 * tp + fp + fn
        )

        dice = (
            2 * tp / dice_denominator
            if dice_denominator > 0
            else np.nan
        )

        records.append({
            "gt_coverage": gt_coverage,
            "pred_coverage": pred_coverage,
            "error_pp": error,
            "absolute_error_pp": abs(error),
            "iou": iou,
            "dice": dice,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "positive_image": int(gt_pixels > 0),
            "empty_false_positive": int(
                gt_pixels == 0
                and pred_pixels > 0
            )
        })

    return records


def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


# ==================================================
# VALIDATION
# ==================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion
):

    model.eval()

    losses = []
    records = []

    for images, masks, rois, names in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        rois = rois.to(DEVICE)

        logits = model(images)

        loss = criterion(
            logits,
            masks,
            rois
        )

        losses.append(
            loss.item()
        )

        batch_records = calculate_metrics(
            logits,
            masks,
            rois
        )

        for name, record in zip(
            names,
            batch_records
        ):

            record["image"] = name
            records.append(record)

    df = pd.DataFrame(records)

    tp = int(df["tp"].sum())
    fp = int(df["fp"].sum())
    fn = int(df["fn"].sum())

    metrics = {
        "val_loss": float(np.mean(losses)),

        "val_mae_pp": float(
            df["absolute_error_pp"].mean()
        ),

        "val_rmse_pp": float(
            np.sqrt(
                np.mean(df["error_pp"] ** 2)
            )
        ),

        "val_bias_pp": float(
            df["error_pp"].mean()
        ),

        "val_mean_iou": float(
            df["iou"].mean()
        ),

        "val_mean_dice": float(
            df["dice"].mean()
        ),

        "val_global_iou": safe_divide(
            tp,
            tp + fp + fn
        ),

        "val_global_dice": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "val_precision": safe_divide(
            tp,
            tp + fp
        ),

        "val_recall": safe_divide(
            tp,
            tp + fn
        ),

        "val_empty_false_positives": int(
            df["empty_false_positive"].sum()
        )
    }

    return metrics, df


# ==================================================
# TRAIN ONE EXPERIMENT
# ==================================================

def train_experiment(experiment):

    set_seed(SEED)

    dataset = DATASET_ROOT / experiment

    output = (
        RUNS_ROOT
        / f"seagrass_v4_{experiment.lower()}"
    )

    if output.exists():

        raise RuntimeError(
            f"Output already exists: {output}\n"
            "Existing experiment will not be overwritten."
        )

    # ----------------------------------------------
    # DATA LOADERS
    # ----------------------------------------------

    train_dataset = SeagrassDataset(
        dataset / "train",
        augment=True
    )

    valid_dataset = SeagrassDataset(
        dataset / "valid",
        augment=False
    )

    expected = EXPERIMENTS[experiment]

    if len(train_dataset) != expected["train_count"]:
        raise RuntimeError(
            "Unexpected training image count"
        )

    if len(valid_dataset) != expected["valid_count"]:
        raise RuntimeError(
            "Unexpected validation image count"
        )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    # ----------------------------------------------
    # MODEL
    # ----------------------------------------------

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1
    ).to(DEVICE)

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    criterion = ROIMaskedBCEDiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    # Save identical initial weights for comparison.

    torch.save(
        model.state_dict(),
        output / "initial.pt"
    )

    # Compare tensor contents, not checkpoint metadata.

    initial_digest = hashlib.sha256()

    for name, tensor in model.state_dict().items():

        initial_digest.update(
            name.encode("utf-8")
        )

        initial_digest.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    initial_weights_hash = (
        initial_digest.hexdigest()
    )

    run_config = {
        **CONFIG,
        "experiment": experiment,
        "description": expected["description"],
        "device": str(DEVICE),
        "training_images": len(train_dataset),
        "validation_images": len(valid_dataset),
        "training_batches": len(train_loader),
        "validation_batches": len(valid_loader),
        "parameters": parameters,
        "trainable_parameters": trainable_parameters,
        "initial_weights_hash": initial_weights_hash,
        "validation_threshold": THRESHOLD,
        "checkpoint_selection": "minimum_validation_loss",
        "encoder_batchnorm_statistics_frozen": True,
        "augmentation": {
            "horizontal_flip_probability": 0.5,
            "vertical_flip_probability": 0.5,
            "brightness_probability": 0.5,
            "brightness_range": [0.8, 1.2]
        },
        "torch_version": torch.__version__,
        "smp_version": smp.__version__,
        "historical_test_loaded": False,
        "supplementary_validation_loaded": False
    }

    with open(
        output / "training_config.json",
        "w"
    ) as file:

        json.dump(
            run_config,
            file,
            indent=4
        )

    print("\n" + "=" * 65)

    print(
        f"OCEAN-NET TRAINING: {experiment}"
    )

    print("=" * 65)

    print("Description:", expected["description"])
    print("Device:", DEVICE)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(valid_dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(valid_loader))
    print("Architecture: U-Net")
    print("Encoder: ResNet34")
    print("Parameters:", f"{parameters:,}")
    print("Input size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Patience:", PATIENCE)
    print("Learning rate:", LEARNING_RATE)
    print("Seed:", SEED)
    print("Initial weights hash:", initial_weights_hash)

    print("\nHistorical test: NOT LOADED")
    print("Supplementary validation: NOT LOADED")

    # ----------------------------------------------
    # TRAINING LOOP
    # ----------------------------------------------

    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0

    history = []

    total_optimizer_steps = 0

    synchronize()
    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        synchronize()
        epoch_start = time.perf_counter()

        model.train()

        freeze_encoder_batchnorm(model)

        training_losses = []

        for images, masks, rois, _ in train_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            rois = rois.to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(images)

            loss = criterion(
                logits,
                masks,
                rois
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}"
                )

            loss.backward()

            optimizer.step()

            total_optimizer_steps += 1

            training_losses.append(
                loss.item()
            )

        train_loss = float(
            np.mean(training_losses)
        )

        metrics, per_image = validate(
            model,
            valid_loader,
            criterion
        )

        val_loss = metrics["val_loss"]

        if not np.isfinite(val_loss):
            raise RuntimeError(
                f"Non-finite validation loss at epoch {epoch}"
            )

        synchronize()

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        improved = val_loss < best_loss

        if improved:

            best_loss = val_loss
            best_epoch = epoch
            no_improvement = 0

            torch.save(
                model.state_dict(),
                output / "best.pt"
            )

            per_image.to_csv(
                output / "best_validation_per_image.csv",
                index=False
            )

        else:

            no_improvement += 1

        torch.save(
            model.state_dict(),
            output / "last.pt"
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **metrics,
            "epoch_seconds": epoch_seconds,
            "optimizer_steps": total_optimizer_steps,
            "best_checkpoint": improved
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            output / "history.csv",
            index=False
        )

        marker = (
            " | BEST"
            if improved
            else ""
        )

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | "
            f"MAE: {metrics['val_mae_pp']:.4f} pp | "
            f"IoU: {metrics['val_mean_iou']:.4f} | "
            f"Dice: {metrics['val_mean_dice']:.4f} | "
            f"Time: {epoch_seconds:.1f}s"
            f"{marker}",
            flush=True
        )

        if no_improvement >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}"
            )

            break

    # ----------------------------------------------
    # FINAL EXPERIMENT SUMMARY
    # ----------------------------------------------

    synchronize()

    elapsed_minutes = (
        time.perf_counter() - start_time
    ) / 60.0

    history_df = pd.DataFrame(history)

    best_record = history_df.loc[
        history_df["epoch"] == best_epoch
    ].iloc[0]

    summary = {
        "experiment": experiment,
        "training_images": len(train_dataset),
        "validation_images": len(valid_dataset),
        "parameters": parameters,
        "best_epoch": best_epoch,
        "completed_epochs": len(history),
        "optimizer_steps": total_optimizer_steps,
        "best_epoch_optimizer_steps": int(
            best_record["optimizer_steps"]
        ),
        "best_val_loss": best_loss,
        "best_val_mae_pp": float(
            best_record["val_mae_pp"]
        ),
        "best_val_rmse_pp": float(
            best_record["val_rmse_pp"]
        ),
        "best_val_bias_pp": float(
            best_record["val_bias_pp"]
        ),
        "best_val_mean_iou": float(
            best_record["val_mean_iou"]
        ),
        "best_val_mean_dice": float(
            best_record["val_mean_dice"]
        ),
        "best_val_global_iou": float(
            best_record["val_global_iou"]
        ),
        "best_val_global_dice": float(
            best_record["val_global_dice"]
        ),
        "best_val_precision": float(
            best_record["val_precision"]
        ),
        "best_val_recall": float(
            best_record["val_recall"]
        ),
        "training_minutes": elapsed_minutes,
        "initial_weights_hash": initial_weights_hash,
        "best_weights_sha256": sha256(
            output / "best.pt"
        ),
        "validation_threshold": THRESHOLD,
        "historical_test_loaded": False,
        "supplementary_validation_loaded": False
    }

    pd.DataFrame([summary]).to_csv(
        output / "experiment_summary.csv",
        index=False
    )

    print("\n===== EXPERIMENT COMPLETED =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nBest weights:", output / "best.pt")

    del model
    del optimizer
    del criterion
    del train_loader
    del valid_loader

    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    elif DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return summary


# ==================================================
# COMPARE COMPLETED EXPERIMENTS
# ==================================================

def compare_completed_experiments():

    summaries = []

    for experiment in EXPERIMENTS:

        path = (
            RUNS_ROOT
            / f"seagrass_v4_{experiment.lower()}"
            / "experiment_summary.csv"
        )

        if path.exists():

            summaries.append(
                pd.read_csv(path)
            )

    if not summaries:
        return

    comparison = pd.concat(
        summaries,
        ignore_index=True
    )

    if len(comparison) > 1:

        if (
            comparison["initial_weights_hash"]
            .nunique() != 1
        ):

            raise RuntimeError(
                "Initial model weights differ "
                "between experiments"
            )

        print("\nInitial model identity: PASS")

    columns = [
        "experiment",
        "training_images",
        "best_epoch",
        "best_val_loss",
        "best_val_mae_pp",
        "best_val_mean_iou",
        "best_val_mean_dice",
        "best_val_global_iou",
        "training_minutes"
    ]

    print("\n===== COMPLETED EXPERIMENTS =====")

    print(
        comparison[columns].to_string(
            index=False
        )
    )

    comparison.to_csv(
        RUNS_ROOT / "seagrass_v4_training_comparison.csv",
        index=False
    )

    print(
        "\nCompleted experiments:",
        len(comparison),
        "/ 3"
    )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=[
            "V2_R",
            "V4A",
            "V4B",
            "all"
        ],
        default="V2_R"
    )

    args = parser.parse_args()

    selected = (
        list(EXPERIMENTS.keys())
        if args.experiment == "all"
        else [args.experiment]
    )

    print("===== OCEAN-NET V4 TRAINING =====")

    print("PyTorch:", torch.__version__)
    print("SMP:", smp.__version__)
    print("Device:", DEVICE)
    print("Selected experiments:", selected)

    for experiment in selected:

        train_experiment(experiment)

        compare_completed_experiments()

    print("\n===== FINAL STATUS =====")

    print("Requested training: COMPLETED")
    print("Original datasets: PRESERVED")
    print("Historical test: NOT LOADED")
    print("Supplementary validation: NOT LOADED")
    print("Threshold optimization: NOT STARTED")
    print("Independent test: NOT STARTED")
