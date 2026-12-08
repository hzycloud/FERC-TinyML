import numpy as np
import torch


def synthetic_features():
    generator = torch.Generator().manual_seed(4)
    return torch.randn(3, 80, 9, generator=generator)


def test_terminal_risk_uses_only_selected_exit_features():
    from ferc_tinyml.risk_score import terminal_risk_scores

    features = synthetic_features()
    exits = np.array([0, 1, 2] * 26 + [0, 2])
    model = torch.nn.Identity()

    class FixedModel(torch.nn.Module):
        def forward(self, values, exit_indices):
            return values[:, 0] + torch.as_tensor(exit_indices).float() * 0.1

    model = FixedModel()
    before = terminal_risk_scores(model, features, exits)
    changed = features.clone()
    changed[2] += 100.0
    after = terminal_risk_scores(model, changed, exits)
    mask = exits != 2
    np.testing.assert_allclose(before[mask], after[mask])
    assert not np.allclose(before[~mask], after[~mask])


def test_terminal_risk_model_learns_synthetic_error_signal():
    from ferc_tinyml.risk_score import (
        fit_terminal_risk_model,
        terminal_risk_scores,
    )

    features = torch.zeros(3, 200, 9)
    labels = torch.zeros(200, dtype=torch.long)
    predictions = torch.zeros(3, 200, dtype=torch.long)
    risky = torch.arange(200) % 2 == 0
    features[:, risky, 0] = 2.0
    features[:, ~risky, 0] = -2.0
    predictions[:, risky] = 1
    exits = np.zeros(200, dtype=np.int64)
    model, report = fit_terminal_risk_model(
        features, predictions, labels,
        epochs=100, learning_rate=.05, seed=7)
    scores = terminal_risk_scores(model, features, exits)
    assert report['parameter_count'] == 13
    assert scores[risky].mean() > scores[~risky].mean() + .5
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))
