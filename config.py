import torch

class CFG:
    # Path to preprocessed dataset
    DATA_DIR      = "./processed_skin"  # Default to local path, can be overridden in training script
    IMG_SIZE      = 224
    BATCH_SIZE    = 32
    EPOCHS        = 20
    FOLDS         = 5
    NUM_CLASSES   = 7
    DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
    SEED          = 42
    MODEL_NAME    = "efficientnet_b3"
    MIXED_PREC    = True
    PATIENCE      = 5
    OPTUNA_TRIALS = 15

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL2IDX   = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX2LABEL   = {i: c for i, c in enumerate(CLASS_NAMES)}
