import torch
import torch.nn as nn
import torch.nn.functional as F


class MSELoss(nn.Module):
    def __init__(self, model, weight=None, **kwargs):
        super().__init__()

    def forward(self, input, target):
        return F.mse_loss(input.view(-1), target.view(-1), reduction='mean')


class QLoss(nn.Module):
    """
    Regression loss that minimizes the q-error for each prediction
    """

    def __init__(self, model, weight=None, min_val=1e-5, penalty_negative=1e5, **kwargs):
        self.min_val = min_val
        self.penalty_negative = penalty_negative
        super().__init__()

    def forward(self, input, target):
        prediction, target = input.reshape(-1), target.reshape(-1)
        small = prediction < self.min_val
        # Avoid evaluating log at nonpositive inputs even in an inactive branch:
        # torch.where alone would otherwise propagate NaN gradients.
        log_prediction = torch.log(torch.where(small, torch.ones_like(prediction), prediction))
        log_target = torch.log(torch.where(small, torch.ones_like(target), target))
        # Preserve the original equality branch's gradient; abs(log(p/t)) would
        # choose a different subgradient when prediction == target.
        q_error = torch.where(prediction > target, log_prediction - log_target,
                              log_target - log_prediction)
        return torch.where(small, (1 - prediction) * self.penalty_negative, q_error).mean()
