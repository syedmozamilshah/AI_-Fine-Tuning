import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import itertools

# --------------------------------------------------------------------------------------
# Ensure we are using a CUDA GPU (do NOT train on CPU)
# --------------------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != "cuda":
    raise RuntimeError(
        "No CUDA GPU found. Install a GPU-enabled PyTorch and drivers so "
        "training runs on the GPU, not the CPU."
    )
print("Using device:", device)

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

image_dir = Path("aptos-augmented-images")

if not image_dir.exists():
    raise FileNotFoundError(
        f"Dataset folder '{image_dir}' not found. "
        "Make sure the 'aptos-augmented-images' directory is in the project root."
    )

# Get filepaths and labels
filepaths = list(image_dir.glob(r"**/*.png"))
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

# --------------------------------------------------------------------------------------
# Train / test split and data generators
# --------------------------------------------------------------------------------------

train_df, test_df = train_test_split(image_df, train_size=0.8, shuffle=True, random_state=1)

IMG_SIZE = (224, 224)
BATCH_SIZE = 12
NUM_CLASSES = 5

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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "Filepath"]
        label_str = str(self.df.loc[idx, "Label"])
        image = plt.imread(img_path)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        image = transforms.functional.to_pil_image(image)
        if self.transform:
            image = self.transform(image)
        label = int(label_str)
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
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = EfficientNetB7Classifier(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # ----------------------------------------------------------------------------------
    # Training with early stopping to avoid memorization
    # ----------------------------------------------------------------------------------

    EPOCHS = 30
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
        # Save confusion matrix to file instead of blocking with an interactive window
        os.makedirs("PLOTS", exist_ok=True)
        plt.savefig(os.path.join("PLOTS", "confusion_matrix.png"))
        plt.close()

    finally:
        # ----------------------------------------------------------------------------------
        # Save trained model for GUI / API usage (PyTorch)
        # This runs even if evaluation / plotting is interrupted.
        # ----------------------------------------------------------------------------------

        os.makedirs("MODELS", exist_ok=True)
        model_path = os.path.join("MODELS", "efficientnetb7_20.pt")
        torch.save(model.state_dict(), model_path)
        print(f"Saved trained PyTorch model to: {model_path}")


if __name__ == "__main__":
    # Required on Windows when using torch DataLoader with num_workers > 0
    import multiprocessing as mp

    mp.freeze_support()
    main()
