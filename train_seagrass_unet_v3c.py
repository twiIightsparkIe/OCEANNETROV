
from pathlib import Path
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "dataset/seagrass_unet_v2"
OUTPUT = ROOT / "runs/seagrass_unet_v3c"

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}"
    )

SEED = 42
IMAGE_SIZE = 512
BATCH_SIZE = 2
EPOCHS = 80
PATIENCE = 15
LEARNING_RATE = 0.0001
EPSILON = 1e-6

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("===== OCEAN-NET U-NET V3-C =====")
print("Device:", DEVICE)
print("Experiment: U-Net++ Architecture")
print("Architecture: U-Net++ ResNet34")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Loss: ROI-aware BCE + Dice")
print("Seed:", SEED)

# ==========================================
# DATASET
# ==========================================

class SeagrassDataset(Dataset):

    def __init__(self, split, augment=False):

        self.folder = DATASET / split
        self.augment = augment

        self.images = sorted(
            p for p in (self.folder / "images").iterdir()
            if p.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }
        )

        # Support existing dataset folder names

        self.mask_folder = self.folder / "masks"

        if not self.mask_folder.exists():
            self.mask_folder = (
                self.folder / "seagrass_masks"
            )

        self.roi_folder = self.folder / "roi_masks"

        for path in self.images:

            mask_path = (
                self.mask_folder
                / f"{path.stem}.png"
            )

            roi_path = (
                self.roi_folder
                / f"{path.stem}.png"
            )

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            if not roi_path.exists():
                raise FileNotFoundError(roi_path)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        path = self.images[index]

        image = cv2.imread(str(path))

        mask = cv2.imread(
            str(
                self.mask_folder
                / f"{path.stem}.png"
            ),
            cv2.IMREAD_GRAYSCALE
        )

        roi = cv2.imread(
            str(
                self.roi_folder
                / f"{path.stem}.png"
            ),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None or roi is None:
            raise RuntimeError(
                f"Cannot read sample: {path.name}"
            )

        if image.shape[:2] != mask.shape:
            raise RuntimeError(
                f"Mask dimension mismatch: {path.name}"
            )

        if mask.shape != roi.shape:
            raise RuntimeError(
                f"ROI dimension mismatch: {path.name}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE)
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

        if not np.any(roi > 0):
            raise RuntimeError(
                f"Empty ROI: {path.name}"
            )

        # ==================================
        # TRAINING AUGMENTATION
        # Same as V2 baseline
        # ==================================

        if self.augment:

            if random.random() < 0.5:

                image = cv2.flip(image, 1)
                mask = cv2.flip(mask, 1)
                roi = cv2.flip(roi, 1)

            if random.random() < 0.5:

                image = cv2.flip(image, 0)
                mask = cv2.flip(mask, 0)
                roi = cv2.flip(roi, 0)

            if random.random() < 0.5:

                brightness = random.uniform(
                    0.8,
                    1.2
                )

                image = np.clip(
                    image.astype(np.float32)
                    * brightness,
                    0,
                    255
                ).astype(np.uint8)

        # ImageNet normalization

        image = image.astype(np.float32) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        image = (image - mean) / std

        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        ).float()

        mask = torch.from_numpy(
            (mask > 0).astype(np.float32)
        ).unsqueeze(0)

        roi = torch.from_numpy(
            (roi > 0).astype(np.float32)
        ).unsqueeze(0)

        return image, mask, roi


# ==========================================
# DATA LOADERS
# ==========================================

train_dataset = SeagrassDataset(
    "train",
    augment=True
)

valid_dataset = SeagrassDataset(
    "valid",
    augment=False
)

assert len(train_dataset) == 34, (
    "Unexpected training image count"
)

assert len(valid_dataset) == 8, (
    "Unexpected validation image count"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\n===== DATASET SUMMARY =====")
print("Training images:", len(train_dataset))
print("Validation images:", len(valid_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(valid_loader))
print("Reserved test: NOT LOADED")

# ==========================================
# U-NET++ MODEL
# Main architectural change
# ==========================================

model = smp.UnetPlusPlus(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\n===== MODEL SUMMARY =====")

print(
    "Total parameters:",
    f"{total_parameters:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

# ==========================================
# ROI-AWARE BCE + DICE LOSS
# ==========================================

def roi_loss(logits, targets, roi):

    # Binary cross entropy inside ROI

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none"
    )

    bce = (
        (bce * roi).sum()
        / roi.sum().clamp_min(1)
    )

    # Soft Dice Loss inside ROI

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities * roi
    targets = targets * roi

    intersection = (
        probabilities * targets
    ).sum()

    denominator = (
        probabilities.sum()
        + targets.sum()
    )

    dice_score = (
        2 * intersection + EPSILON
    ) / (
        denominator + EPSILON
    )

    dice_loss = 1 - dice_score

    return bce + dice_loss


# ==========================================
# VALIDATION
# ==========================================

def validate():

    model.eval()

    losses = []
    coverage_errors = []
    ious = []
    dices = []

    with torch.no_grad():

        for images, masks, rois in valid_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            rois = rois.to(DEVICE)

            logits = model(images)

            loss = roi_loss(
                logits,
                masks,
                rois
            )

            losses.append(loss.item())

            predictions = (
                torch.sigmoid(logits) > 0.5
            ).float() * rois

            masks = masks * rois

            for pred, gt, roi in zip(
                predictions,
                masks,
                rois
            ):

                intersection = (
                    pred * gt
                ).sum().item()

                pred_pixels = pred.sum().item()
                gt_pixels = gt.sum().item()
                roi_pixels = roi.sum().item()

                union = (
                    pred_pixels
                    + gt_pixels
                    - intersection
                )

                if union > 0:

                    ious.append(
                        intersection / union
                    )

                denominator = (
                    pred_pixels + gt_pixels
                )

                if denominator > 0:

                    dices.append(
                        2 * intersection
                        / denominator
                    )

                gt_coverage = (
                    100 * gt_pixels
                    / max(roi_pixels, 1)
                )

                pred_coverage = (
                    100 * pred_pixels
                    / max(roi_pixels, 1)
                )

                coverage_errors.append(
                    abs(
                        pred_coverage
                        - gt_coverage
                    )
                )

    return {
        "val_loss": float(np.mean(losses)),

        "val_mae": float(
            np.mean(coverage_errors)
        ),

        "val_iou": (
            float(np.mean(ious))
            if ious else np.nan
        ),

        "val_dice": (
            float(np.mean(dices))
            if dices else np.nan
        )
    }


# ==========================================
# TRAINING
# ==========================================

history = []

best_loss = float("inf")
best_epoch = 0
no_improvement = 0

training_start = time.perf_counter()

print("\n===== TRAINING STARTED =====")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    model.train()

    # Preserve V2 encoder BatchNorm behavior

    for module in model.encoder.modules():

        if isinstance(
            module,
            torch.nn.BatchNorm2d
        ):
            module.eval()

    train_losses = []

    for images, masks, rois in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        rois = rois.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        loss = roi_loss(
            logits,
            masks,
            rois
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}"
            )

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    train_loss = float(
        np.mean(train_losses)
    )

    metrics = validate()

    if not np.isfinite(metrics["val_loss"]):
        raise RuntimeError(
            f"Invalid validation loss at epoch {epoch}"
        )

    epoch_seconds = (
        time.perf_counter() - epoch_start
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        **metrics,
        "epoch_seconds": epoch_seconds
    })

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {metrics['val_loss']:.4f} | "
        f"MAE: {metrics['val_mae']:.2f} pp | "
        f"IoU: {metrics['val_iou']:.4f} | "
        f"Dice: {metrics['val_dice']:.4f} | "
        f"Time: {epoch_seconds:.1f}s",
        flush=True
    )

    # Save best checkpoint by validation loss

    if metrics["val_loss"] < best_loss:

        best_loss = metrics["val_loss"]
        best_epoch = epoch
        no_improvement = 0

        torch.save(
            model.state_dict(),
            OUTPUT / "best.pt"
        )

        print("  Best model saved!")

    else:

        no_improvement += 1

    pd.DataFrame(history).to_csv(
        OUTPUT / "training_history.csv",
        index=False
    )

    if no_improvement >= PATIENCE:

        print("\nEarly stopping triggered")
        break

# ==========================================
# SAVE LAST CHECKPOINT
# ==========================================

torch.save(
    model.state_dict(),
    OUTPUT / "last.pt"
)

training_seconds = (
    time.perf_counter() - training_start
)

# ==========================================
# FINAL RESULTS
# ==========================================

history_df = pd.DataFrame(history)

best_metrics = history_df.loc[
    history_df["epoch"] == best_epoch
].iloc[0]

print("\n===== TRAINING COMPLETE =====")
print("Experiment: V3-C Architecture")
print("Architecture: U-Net++ ResNet34")
print("Resolution:", IMAGE_SIZE)
print("Loss: ROI-aware BCE + Dice")

print(
    "Total parameters:",
    f"{total_parameters:,}"
)

print("Best epoch:", best_epoch)
print("Best validation loss:", best_loss)

print(
    "Validation MAE:",
    f"{best_metrics['val_mae']:.4f} pp"
)

print(
    "Validation IoU:",
    f"{best_metrics['val_iou']:.4f}"
)

print(
    "Validation Dice:",
    f"{best_metrics['val_dice']:.4f}"
)

print(
    "Total training time:",
    f"{training_seconds / 60:.2f} minutes"
)

print("Best weights:", OUTPUT / "best.pt")
print("Last weights:", OUTPUT / "last.pt")

print(
    "Training history:",
    OUTPUT / "training_history.csv"
)

# ==========================================
# SAVE EXPERIMENT CONFIGURATION
# ==========================================

experiment_summary = pd.DataFrame([{
    "experiment": "V3-C",
    "architecture": "UnetPlusPlus",
    "encoder": "resnet34",
    "encoder_weights": "imagenet",
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "seed": SEED,
    "loss": "ROI-aware BCE + Dice",
    "training_images": len(train_dataset),
    "validation_images": len(valid_dataset),
    "total_parameters": total_parameters,
    "trainable_parameters": trainable_parameters,
    "best_epoch": best_epoch,
    "best_val_loss": best_loss,
    "val_mae": best_metrics["val_mae"],
    "val_iou": best_metrics["val_iou"],
    "val_dice": best_metrics["val_dice"],
    "training_seconds": training_seconds
}])

experiment_summary.to_csv(
    OUTPUT / "experiment_summary.csv",
    index=False
)

print("\nReserved test remains untouched.")
