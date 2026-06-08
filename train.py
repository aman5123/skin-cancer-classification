import os
import gc
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
import optuna
from optuna.samplers import TPESampler

from config import CFG, CLASS_NAMES
from dataset import build_dataframe, get_transforms, SkinDataset
from model import build_model, FocalLoss
from utils import mixup_data, mixup_criterion, plot_history, plot_confusion_matrix

def set_seed(seed):
    """Sets random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_epoch(model, loader, optimizer, scheduler, criterion, scaler, use_mixup=True):
    model.train()
    total_loss = correct = n = 0
    
    for imgs, labels in loader:
        imgs = imgs.to(CFG.DEVICE)
        labels = labels.to(CFG.DEVICE)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=CFG.MIXED_PREC):
            if use_mixup:
                imgs, ya, yb, lam = mixup_data(imgs, labels)
                logits = model(imgs)
                loss = mixup_criterion(criterion, logits, ya, yb, lam)
            else:
                logits = model(imgs)
                loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += imgs.size(0)
        
    return total_loss / n, correct / n

def val_epoch(model, loader, criterion):
    model.eval()
    total_loss = correct = n = 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(CFG.DEVICE)
            labels = labels.to(CFG.DEVICE)
            
            with autocast(enabled=CFG.MIXED_PREC):
                logits = model(imgs)
                loss = criterion(logits, labels)
                
            total_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            n += imgs.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return total_loss / n, correct / n, all_preds, all_labels

def run_optuna(df, class_weights_tensor, n_trials=CFG.OPTUNA_TRIALS):
    """Runs Optuna hyperparameter optimization on Fold 1."""
    print("\n" + "="*55)
    print(f"  RUNNING OPTUNA HYPERPARAMETER SEARCH ({n_trials} Trials)")
    print("="*55)
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        gamma = trial.suggest_float("gamma", 0.5, 3.0)

        # First fold split
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=CFG.SEED)
        train_idx, val_idx = list(skf.split(df, df["label"]))[0]

        train_loader = DataLoader(
            SkinDataset(df.iloc[train_idx], get_transforms("train")),
            batch_size=CFG.BATCH_SIZE, shuffle=True,
            num_workers=2, pin_memory=True
        )
        val_loader = DataLoader(
            SkinDataset(df.iloc[val_idx], get_transforms("val")),
            batch_size=CFG.BATCH_SIZE, shuffle=False,
            num_workers=2, pin_memory=True
        )

        model = build_model(dropout=dropout).to(CFG.DEVICE)
        criterion = FocalLoss(alpha=class_weights_tensor, gamma=gamma)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr,
            steps_per_epoch=len(train_loader), epochs=3
        )
        scaler = GradScaler(enabled=CFG.MIXED_PREC)

        best_acc = 0.0
        # Train for 3 proxy epochs
        for _ in range(3):   
            train_epoch(model, train_loader, optimizer, scheduler, criterion, scaler, use_mixup=True)
            _, acc, _, _ = val_epoch(model, val_loader, criterion)
            best_acc = max(best_acc, acc)

        del model, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()
        return best_acc

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=CFG.SEED))
    study.optimize(objective, n_trials=n_trials)
    
    print("\n Best hyperparameters found:")
    for k, v in study.best_params.items():
        print(f"   {k:15s}: {v:.6f}" if isinstance(v, float) else f"   {k}: {v}")
        
    return study.best_params

def main():
    parser = argparse.ArgumentParser(description="Train Skin Cancer Classifier on HAM10000 Dataset")
    parser.path_args = parser.add_argument("--data_dir", type=str, default=CFG.DATA_DIR, help="Path to preprocessed dataset folder")
    parser.add_argument("--epochs", type=str, default=str(CFG.EPOCHS), help="Number of training epochs per fold")
    parser.add_argument("--folds", type=int, default=CFG.FOLDS, help="Number of cross-validation folds")
    parser.add_argument("--skip_optuna", action="store_true", help="Skip Optuna hyperparameter optimization")
    parser.add_argument("--optuna_trials", type=int, default=CFG.OPTUNA_TRIALS, help="Number of Optuna trials")
    
    # Allow manually specifying parameters if skipping optuna
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (if skipping Optuna)")
    parser.add_argument("--dropout", type=float, default=0.3, help="Classifier dropout rate (if skipping Optuna)")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay (if skipping Optuna)")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal loss gamma (if skipping Optuna)")
    
    args = parser.parse_args()
    epochs = int(args.epochs)
    
    # 1. Setup seed
    set_seed(CFG.SEED)
    print(f"Device: {CFG.DEVICE}")
    print(f"Loading data from: {args.data_dir}")
    
    # 2. Build DataFrame & Compute Class Weights
    df = build_dataframe(args.data_dir)
    if df.empty:
        raise ValueError(f"No images found in {args.data_dir}. Please check your dataset path.")
        
    labels_arr = df["label"].values
    class_weights = compute_class_weight("balanced", classes=np.unique(labels_arr), y=labels_arr)
    class_weights_tensor = torch.FloatTensor(class_weights).to(CFG.DEVICE)
    
    print("\nClass weights:")
    for name, w in zip(CLASS_NAMES, class_weights):
        print(f"  {name:6s}: {w:.4f}")

    # 3. Hyperparameter optimization or load defaults
    if not args.skip_optuna and args.optuna_trials > 0:
        best_params = run_optuna(df, class_weights_tensor, n_trials=args.optuna_trials)
    else:
        print("\nUsing manual hyperparameters (Optuna skipped)")
        best_params = {
            "lr": args.lr,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "gamma": args.gamma
        }
        for k, v in best_params.items():
            print(f"   {k:15s}: {v}")

    # 4. Stratified K-Fold Cross-Validation Training
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=CFG.SEED)
    oof_preds, oof_labels = [], []
    fold_val_accs = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
        print(f"\n{'='*55}")
        print(f"  FOLD {fold+1} / {args.folds}")
        print(f"{'='*55}")

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        train_loader = DataLoader(
            SkinDataset(train_df, get_transforms("train")),
            batch_size=CFG.BATCH_SIZE, shuffle=True,
            num_workers=2, pin_memory=True
        )
        val_loader = DataLoader(
            SkinDataset(val_df, get_transforms("val")),
            batch_size=CFG.BATCH_SIZE, shuffle=False,
            num_workers=2, pin_memory=True
        )

        model = build_model(dropout=best_params["dropout"]).to(CFG.DEVICE)
        criterion = FocalLoss(alpha=class_weights_tensor, gamma=best_params["gamma"])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=best_params["lr"],
            weight_decay=best_params["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=best_params["lr"],
            steps_per_epoch=len(train_loader),
            epochs=epochs, pct_start=0.1, anneal_strategy="cos"
        )
        scaler = GradScaler(enabled=CFG.MIXED_PREC)

        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_acc = 0.0
        patience_ctr = 0
        best_preds = []
        best_lbls = []
        ckpt_path = f"best_fold{fold+1}.pth"

        for epoch in range(epochs):
            tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, scheduler, criterion, scaler, use_mixup=True)
            vl_loss, vl_acc, preds, lbls = val_epoch(model, val_loader, criterion)

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(vl_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(vl_acc)

            flag = ""
            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                best_preds, best_lbls = preds, lbls
                torch.save(model.state_dict(), ckpt_path)
                patience_ctr = 0
                flag = "  ← saved ✓"
            else:
                patience_ctr += 1

            print(f"  Ep {epoch+1:02d}/{epochs} | "
                  f"TrLoss {tr_loss:.4f}  TrAcc {tr_acc:.4f} | "
                  f"VlLoss {vl_loss:.4f}  VlAcc {vl_acc:.4f}{flag}")

            if patience_ctr >= CFG.PATIENCE:
                print(f"  ⏹  Early stop at epoch {epoch+1}")
                break

        fold_val_accs.append(best_val_acc)
        oof_preds.extend(best_preds)
        oof_labels.extend(best_lbls)

        # Plot performance curves and confusion matrix for fold
        plot_history(history, fold=fold+1)
        plot_confusion_matrix(best_lbls, best_preds, fold=fold+1)

        del model, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Out of Fold Summary
    print("\n" + "="*55)
    print("  FINAL OUT-OF-FOLD RESULTS")
    print("="*55)
    for i, acc in enumerate(fold_val_accs):
        print(f"  Fold {i+1}: {acc:.4f}")
    print(f"\n  Mean Accuracy : {np.mean(fold_val_accs):.4f}")
    print(f"  Std Dev       : {np.std(fold_val_accs):.4f}")

    plot_confusion_matrix(oof_labels, oof_preds, fold="OOF")
    print("\n All training runs complete! Checkpoints saved as: best_fold1.pth ... best_fold5.pth")

if __name__ == "__main__":
    main()
