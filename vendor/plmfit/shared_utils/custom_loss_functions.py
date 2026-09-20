import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedWeightedCrossEntropyLoss(nn.Module):

    def __init__(self, class_weights=None, reduction='mean', ignore_index=-100):
        super().__init__()
        self.reduction = reduction
        self.ignore_index = ignore_index
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float)
            self.register_buffer('weight', weight_tensor)
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.weight, reduction=self.reduction, ignore_index=self.ignore_index)
