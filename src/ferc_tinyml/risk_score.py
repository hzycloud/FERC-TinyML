"""Lightweight terminal error-risk score for the CIC gate."""
import numpy as np
import torch
from torch import nn


class TerminalRiskModel(nn.Module):
    """Shared linear error-risk model with a learned exit bias."""

    def __init__(self, feature_count, exit_count):
        super().__init__()
        if feature_count < 1 or exit_count < 2:
            raise ValueError('Invalid terminal-risk dimensions')
        self.feature_count = int(feature_count)
        self.exit_count = int(exit_count)
        self.linear = nn.Linear(feature_count + exit_count, 1)

    def forward(self, features, exit_indices):
        features = torch.as_tensor(features, dtype=torch.float32)
        exit_indices = torch.as_tensor(exit_indices, dtype=torch.long)
        if features.ndim != 2 or features.shape[1] != self.feature_count:
            raise ValueError('Unexpected terminal-risk feature shape')
        if exit_indices.shape != (len(features),):
            raise ValueError('One exit index is required per feature row')
        if torch.any(exit_indices < 0) or torch.any(exit_indices >= self.exit_count):
            raise ValueError('Exit index outside terminal-risk range')
        one_hot = torch.nn.functional.one_hot(
            exit_indices, num_classes=self.exit_count).float()
        return self.linear(torch.cat([features, one_hot], dim=1)).squeeze(1)

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())


def fit_terminal_risk_model(features, exit_predictions, labels,
                            epochs=200, learning_rate=.03, seed=42):
    """Fit terminal error probability using router-fit rows only."""
    features = torch.as_tensor(features, dtype=torch.float32).detach().clone()
    predictions = torch.as_tensor(
        exit_predictions, dtype=torch.long).detach().clone()
    labels = torch.as_tensor(labels, dtype=torch.long).detach().clone()
    if features.ndim != 3:
        raise ValueError('features must have shape exits x samples x features')
    exits, samples, feature_count = features.shape
    if predictions.shape != (exits, samples):
        raise ValueError('Predictions must align with features')
    if labels.shape != (samples,):
        raise ValueError('Labels must align with samples')
    if not torch.isfinite(features).all():
        raise ValueError('Terminal-risk features must be finite')
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive')

    exit_ids = torch.arange(exits).repeat_interleave(samples)
    flat_features = features.reshape(exits * samples, feature_count)
    flat_predictions = predictions.reshape(-1)
    flat_labels = labels.repeat(exits)
    targets = (flat_predictions != flat_labels).float()
    positive = float(targets.sum())
    negative = float(len(targets) - positive)
    pos_weight = torch.tensor(
        min(max(negative / positive if positive else 1.0, .25), 10.0))

    torch.manual_seed(seed)
    model = TerminalRiskModel(feature_count, exits)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(flat_features, exit_ids)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite terminal-risk loss')
        loss.backward()
        optimizer.step()
        history.append({
            'epoch': epoch + 1,
            'terminal_error_loss': float(loss.detach()),
        })
    model.eval()
    return model, {
        'status': 'COMPLETED',
        'scope': 'cross-exit terminal error probability learned on router-fit',
        'parameter_count': model.parameter_count(),
        'parameter_bytes_fp32': model.parameter_count() * 4,
        'positive_rate': float(targets.mean()),
        'pos_weight': float(pos_weight),
        'epochs': history,
        'online_future_information': False,
    }


@torch.inference_mode()
def terminal_risk_scores(model, features, exit_indices):
    """Score only the features from the route's terminal exit."""
    features = torch.as_tensor(features, dtype=torch.float32)
    exit_indices = np.asarray(exit_indices, dtype=np.int64)
    if features.ndim != 3 or exit_indices.shape != (features.shape[1],):
        raise ValueError('Features and terminal exits have incompatible shapes')
    rows = torch.arange(features.shape[1])
    terminal_features = features[
        torch.as_tensor(exit_indices, dtype=torch.long), rows]
    return torch.sigmoid(
        model(terminal_features, exit_indices)).numpy()
