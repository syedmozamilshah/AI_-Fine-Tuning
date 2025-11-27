import os
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import itertools

# Note: device selection happens after parsing args so the user can allow CPU when desired

# --------------------------------------------------------------------------------------
# Load local APTOS augmented dataset from the project folder (no Colab / Kaggle needed)
# --------------------------------------------------------------------------------------
# Expected structure (already present in this repo):
#   aptos-augmented-images/
#       0/
#       1/
#       2/
#       3/
#       4/
# Each subfolder contains PNG images for that class.
# We do NOT rename folders; their names ("0".."4") are treated as label strings.

parser = argparse.ArgumentParser(description='Fine-tune EfficientNetB7 on local dataset')
parser.add_argument('--image-dir', type=str, default='aptos-augmented-images', help='Path to image dataset folder')
parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
parser.add_argument('--batch-size', type=int, default=12, help='Batch size')
parser.add_argument('--num-workers', type=int, default=2, help='Number of DataLoader workers')
parser.add_argument('--no-save', action='store_true', help='Do not save models or plots (avoid creating files)')
parser.add_argument('--allow-cpu', action='store_true', help='Allow training on CPU if CUDA is not available')
parser.add_argument('--use-full-dataset', action='store_true', help='Train on the entire dataset with no held-out validation split')
parser.add_argument('--target-acc', type=float, default=None, help='Stop training early when train or val accuracy reaches this value (e.g. 0.85)')
args = parser.parse_args()

# Select device after args so user can opt into CPU with --allow-cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != "cuda" and not args.allow_cpu:
    raise RuntimeError(
        "No CUDA GPU found. Use --allow-cpu to permit training on CPU, or install CUDA-enabled PyTorch/drivers."
    )
print("Using device:", device)

image_dir = Path(args.image_dir)

if not image_dir.exists():
    raise FileNotFoundError(
        f"Dataset folder '{image_dir}' not found. "
        "Make sure the 'aptos-augmented-images' directory is in the project root."
    )

# Get filepaths and labels (support common image extensions, case-insensitive)
extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
filepaths = [p for p in image_dir.rglob('*') if p.suffix.lower() in extensions]
if len(filepaths) == 0:
    raise RuntimeError(
        f"No PNG files found under '{image_dir}'. Check that the dataset is extracted correctly."
    )

labels = [os.path.split(os.path.split(str(p))[0])[1] for p in filepaths]

filepaths = pd.Series(filepaths, name="Filepath").astype(str)
labels = pd.Series(labels, name="Label")

# Concatenate filepaths and labels
image_df = pd.concat([filepaths, labels], axis=1)

# Shuffle the DataFrame and reset index
image_df = image_df.sample(frac=1, random_state=1).reset_index(drop=True)

print("Sample of dataset:")
print(image_df.head(3))

# Optional: display basic class distribution (can be commented out if not needed)
vc = image_df["Label"].value_counts()
print("Class distribution:")
print(vc)

# Compute number of classes dynamically to match provided dataset
NUM_CLASSES = int(image_df['Label'].nunique())
print(f"Detected {NUM_CLASSES} classes from dataset labels")

# --------------------------------------------------------------------------------------
# Train / test split and data generators
# --------------------------------------------------------------------------------------

train_df, test_df = train_test_split(image_df, train_size=0.8, shuffle=True, random_state=1)

# Optionally train on the entire dataset (no held-out validation). When
# `--use-full-dataset` is provided we set the test split to be the same as
# the training split so evaluation still runs (on the training set).
if args.use_full_dataset:
    print("--use-full-dataset: using the entire dataset for training (no held-out validation).")
    test_df = train_df.copy().reset_index(drop=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = args.batch_size
# NUM_CLASSES was computed above from the dataset labels

# ImageNet stats typically used for EfficientNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

test_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class DRImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        # Build label->int mapping that supports either numeric folders ("0".."4")
        # or named folders like 'NoDR','Mild',... If labels are numeric strings we
        # map them directly to int; otherwise use a canonical mapping if present
        unique_labels = sorted(self.df['Label'].unique())
        # Common named mapping used in some notebooks
        common_map = {
            'NoDR': 0,
            'Mild': 1,
            'Moderate': 2,
            'Severe': 3,
            'ProliferativeDR': 4,
        }
        if all(str(l).isdigit() for l in unique_labels):
            self.label_map = {str(l): int(l) for l in unique_labels}
        elif set(unique_labels).issubset(set(common_map.keys())):
            self.label_map = {k: common_map[k] for k in unique_labels}
        else:
            # Fallback: assign indices by sorted unique label order
            self.label_map = {k: i for i, k in enumerate(unique_labels)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "Filepath"]
        label_str = str(self.df.loc[idx, "Label"])
        # Use PIL for image loading (worker-safe) and ensure RGB
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        # Map label string to integer using built mapping
        if label_str in self.label_map:
            label = int(self.label_map[label_str])
        else:
            try:
                label = int(label_str)
            except Exception:
                raise ValueError(f"Unknown label '{label_str}' encountered and cannot be mapped to int")
        return image, label

# --------------------------------------------------------------------------------------
# Model definition: EfficientNetB7 backbone with custom classification head (PyTorch)
# --------------------------------------------------------------------------------------

class EfficientNetB7Classifier(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.IMAGENET1K_V1)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


def evaluate(model, criterion, device, loader):
    """Evaluate the model on a given DataLoader."""
    model.eval()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, np.array(all_labels), np.array(all_preds)


def main():
    # Build datasets and data loaders INSIDE main so Windows multiprocessing works
    train_dataset = DRImageDataset(train_df, transform=train_transform)
    test_dataset = DRImageDataset(test_df, transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = EfficientNetB7Classifier(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    # Debug prints to confirm progress
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model instantiated on {device}, total parameters: {total_params}")
    print("Starting training loop...")

    # ----------------------------------------------------------------------------------
    # Training with early stopping to avoid memorization
    # ----------------------------------------------------------------------------------

    EPOCHS = args.epochs
    patience = 5
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            running_corrects += (preds == labels).sum().item()
            total += images.size(0)

        train_loss = running_loss / total
        train_acc = running_corrects / total

        val_loss, val_acc, _, _ = evaluate(model, criterion, device, test_loader)

        print(
            f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f} "
            f"train_acc: {train_acc:.4f} val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}"
        )

        # Early stopping on val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_state = model.state_dict()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    "Validation loss did not improve for several epochs, "
                    "stopping to avoid memorization."
                )
                break

        # Extra safety: stop if both train and val accuracy exceed 0.93
        if train_acc > 0.93 and val_acc > 0.93:
            print(
                "Train & validation accuracy reached > 93%, "
                "stopping early to avoid overfitting."
            )
            best_state = model.state_dict()
            break

        # Target-accuracy early stop (user-specified). Stop training when
        # either training accuracy or validation accuracy reaches target.
        if args.target_acc is not None:
            if (train_acc >= args.target_acc) or (val_acc >= args.target_acc):
                print(f"Target accuracy {args.target_acc} reached (train_acc={train_acc:.4f}, val_acc={val_acc:.4f}). Stopping early.")
                best_state = model.state_dict()
                break

    # ----------------------------------------------------------------------------------
    # Evaluation, confusion matrix, and ALWAYS save model (even if something fails)
    # ----------------------------------------------------------------------------------

    try:
        # Load best weights if we have them before evaluation
        if best_state is not None:
            model.load_state_dict(best_state)

        val_loss, val_acc, y_true, y_pred = evaluate(model, criterion, device, test_loader)
        print(f"Final test loss: {val_loss:.4f}, test accuracy: {val_acc:.4f}")

        print("Classification report:")
        print(classification_report(y_true, y_pred))

        cf_matrix = confusion_matrix(y_true, y_pred, normalize="true")
        plt.figure(figsize=(10, 6))
        sns.heatmap(
            cf_matrix,
            annot=True,
            xticklabels=sorted(set(y_true)),
            yticklabels=sorted(set(y_true)),
        )
        plt.title("Normalized Confusion Matrix")
        # Save confusion matrix only when not in no-save mode
        if not args.no_save:
            os.makedirs("PLOTS", exist_ok=True)
            plt.savefig(os.path.join("PLOTS", "confusion_matrix.png"))
        plt.close()

    finally:
        # Save trained model only when not in no-save mode
        if not args.no_save:
            os.makedirs("MODELS", exist_ok=True)
            model_path = os.path.join("MODELS", "efficientnetb7_20.pt")
            torch.save(model.state_dict(), model_path)
            print(f"Saved trained PyTorch model to: {model_path}")
        else:
            print("--no-save set: skipping saving model and plots.")


if __name__ == "__main__":
    # Required on Windows when using torch DataLoader with num_workers > 0
    import multiprocessing as mp

    mp.freeze_support()
    main()
