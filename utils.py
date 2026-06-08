import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASS_NAMES

def mixup_data(x, y, alpha=0.4):
    """
    Applies Mixup augmentation to input features x and target labels y.
    Returns mixed inputs, pairs of targets, and lambda value.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
        
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam

def mixup_criterion(criterion, pred, ya, yb, lam):
    """
    Computes loss for Mixup augmentation.
    """
    return lam * criterion(pred, ya) + (1 - lam) * criterion(pred, yb)

def plot_history(history, fold=0):
    """
    Plots training and validation loss and accuracy curves over epochs.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    axes[0].plot(epochs, history["train_loss"], "o-", label="Train")
    axes[0].plot(epochs, history["val_loss"], "s-", label="Val")
    axes[0].set_title(f"Fold {fold} – Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Accuracy curves
    axes[1].plot(epochs, history["train_acc"], "o-", label="Train")
    axes[1].plot(epochs, history["val_acc"], "s-", label="Val")
    axes[1].set_title(f"Fold {fold} – Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"curve_fold{fold}.png", dpi=150)
    plt.close()

def plot_confusion_matrix(labels, preds, fold=0):
    """
    Plots and saves confusion matrix heatmap, and prints classification report.
    """
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    
    ax.set_title(f"Confusion Matrix – Fold {fold}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    
    plt.tight_layout()
    plt.savefig(f"cm_fold{fold}.png", dpi=150)
    plt.close()
    
    print(f"\n--- Classification Report (Fold {fold}) ---")
    print(classification_report(labels, preds, target_names=CLASS_NAMES))
