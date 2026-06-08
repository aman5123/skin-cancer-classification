import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from config import CFG

class FocalLoss(nn.Module):
    """
    Focal Loss to address class imbalance issues in the HAM10000 dataset.
    Weights easy-to-classify samples less and hard samples more.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha  # Array of class weights (class_weights_tensor)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        
        if self.reduction == "mean":
            return loss.mean()
        else:
            return loss

def build_model(model_name=CFG.MODEL_NAME, num_classes=CFG.NUM_CLASSES, dropout=0.3):
    """
    Builds a pretrained classification model using the timm library and replaces
    the classifier head with custom layers (Dropout -> Linear -> SiLU -> Dropout -> Linear).
    """
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    in_features = model.num_features
    
    # Custom classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(dropout / 2),
        nn.Linear(512, num_classes),
    )
    return model
