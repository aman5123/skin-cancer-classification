import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from config import CFG, CLASS_NAMES, IDX2LABEL
from dataset import build_dataframe, get_transforms, SkinDataset
from model import build_model

def predict_single_image(image_path, model, device):
    """Predicts class and confidence scores for a single skin lesion image."""
    transform = get_transforms(phase="val")
    
    # Load and transform image
    img = Image.open(image_path).convert("RGB")
    transformed = transform(image=np.array(img))["image"]
    transformed = transformed.unsqueeze(0).to(device)  # Add batch dimension
    
    # Run prediction
    model.eval()
    with torch.no_grad():
        logits = model(transformed)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        
    pred_idx = np.argmax(probs)
    pred_label = IDX2LABEL[pred_idx]
    
    print("\n" + "="*45)
    print(f"  PREDICTION FOR: {os.path.basename(image_path)}")
    print("="*45)
    print(f"  Predicted Class : {pred_label.upper()} ({pred_label})")
    print(f"  Confidence      : {probs[pred_idx]*100:.2f}%")
    print("\n  Class Probabilities:")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"    {name:6s}: {probs[idx]*100:.2f}%")
    print("="*45)

def evaluate_test_set(df, model, device):
    """Runs prediction on a test split and outputs standard metrics and plots."""
    # 1. 15% test split as in training notebook
    _, test_df = train_test_split(
        df,
        test_size=0.15,
        stratify=df["label"],
        random_state=42
    )
    test_df = test_df.reset_index(drop=True)
    print(f"\nTest images: {len(test_df)}")
    print(test_df["class_name"].value_counts().to_string())
    
    test_loader = DataLoader(
        SkinDataset(test_df, get_transforms("val")),
        batch_size=CFG.BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    model.eval()
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    test_acc = (all_preds == all_labels).mean()
    print(f"\nTest Accuracy: {test_acc*100:.2f}%")
    
    print("\nPer-Class Report:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))
    
    # Plot 1: Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix — Test Accuracy: {test_acc*100:.2f}%", fontsize=14)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("test_confusion_matrix.png", dpi=150)
    plt.close()
    
    # Plot 2: Per-Class Accuracy Bar Chart
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    per_class_acc = cm_norm.diagonal()
    
    plt.figure(figsize=(10, 5))
    colors = plt.cm.RdYlGn(per_class_acc)
    bars = plt.bar(CLASS_NAMES, per_class_acc * 100, color=colors, edgecolor="black")
    plt.axhline(test_acc * 100, color="blue", linestyle="--", lw=2,
                label=f"Overall = {test_acc*100:.2f}%")
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1,
                 f"{acc*100:.1f}%", ha="center", fontsize=10, fontweight="bold")
    plt.ylim(0, 115)
    plt.title("Per-Class Test Accuracy", fontsize=14)
    plt.xlabel("Skin Condition")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("test_per_class_acc.png", dpi=150)
    plt.close()
    
    # Plot 3: ROC Curves
    y_bin = label_binarize(all_labels, classes=list(range(CFG.NUM_CLASSES)))
    plt.figure(figsize=(10, 8))
    color_cycle = plt.cm.tab10(np.linspace(0, 1, CFG.NUM_CLASSES))
    
    for i, (cls, color) in enumerate(zip(CLASS_NAMES, color_cycle)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{cls} (AUC = {roc_auc:.3f})")
        
    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random = 0.500")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves per Class", fontsize=14)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("test_roc_curves.png", dpi=150)
    plt.close()
    
    # Plot 4: Confidence Correct vs Incorrect
    correct_conf = all_probs[all_preds == all_labels].max(axis=1)
    incorrect_conf = all_probs[all_preds != all_labels].max(axis=1)
    
    plt.figure(figsize=(10, 5))
    plt.hist(correct_conf, bins=30, alpha=0.7, color="green", label=f"Correct ({len(correct_conf)} images)")
    plt.hist(incorrect_conf, bins=30, alpha=0.7, color="red", label=f"Incorrect ({len(incorrect_conf)} images)")
    plt.axvline(0.5, color="black", linestyle="--", lw=1.5)
    plt.title("Model Confidence — Correct vs Incorrect Predictions", fontsize=13)
    plt.xlabel("Confidence (Max Softmax Probability)")
    plt.ylabel("Number of Images")
    plt.legend()
    plt.tight_layout()
    plt.savefig("test_confidence.png", dpi=150)
    plt.close()
    
    print("\nEvaluation complete. Generated test analysis plots in root folder.")

def main():
    parser = argparse.ArgumentParser(description="Inference and Evaluation Script for Skin Cancer Classifier")
    parser.add_argument("--image", type=str, help="Path to a single image for classification")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the saved PyTorch model checkpoint (.pth)")
    parser.add_argument("--data_dir", type=str, default=CFG.DATA_DIR, help="Dataset folder path (required for test evaluation)")
    parser.add_argument("--model_name", type=str, default=CFG.MODEL_NAME, help="Model architecture name")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate used in classifier head")
    
    args = parser.parse_args()
    
    # Load model
    device = torch.device(CFG.DEVICE)
    print(f"Using device: {device}")
    
    model = build_model(model_name=args.model_name, num_classes=CFG.NUM_CLASSES, dropout=args.dropout).to(device)
    
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")
        
    print(f"Loading checkpoint weights from: {args.checkpoint}")
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    
    if args.image:
        # Predict on single image
        if not os.path.exists(args.image):
            raise FileNotFoundError(f"Image not found: {args.image}")
        predict_single_image(args.image, model, device)
    else:
        # Run full test set evaluation
        print(f"Starting test evaluation on dataset from: {args.data_dir}")
        df = build_dataframe(args.data_dir)
        if df.empty:
            raise ValueError(f"No images loaded from: {args.data_dir}")
        evaluate_test_set(df, model, device)

if __name__ == "__main__":
    main()
