"""P11 scorer/module and inference boundaries, not synthetic benchmark claims."""
import numpy as np
import pytest


def test_terminal_score_only_reads_selected_exit():
    from ferc_tinyml.p11_scoring import terminal_scores
    x = np.full((3, 2, 9), np.nan); x[0] = 0
    w = np.zeros((3, 10)); w[0, -1] = 1
    result = terminal_scores(w, x, [0, 0])
    np.testing.assert_allclose(result, 1 / (1 + np.exp(-1)), rtol=1e-6)
    with pytest.raises(ValueError): terminal_scores(w, x, [1, 0])


def test_score_fit_role_and_constant_exit_targets():
    from ferc_tinyml.p11_scoring import fit_score
    x = np.zeros((3, 8, 9)); y = np.zeros((3, 8)); weight = np.ones_like(y)
    with pytest.raises(ValueError, match='score_fit'):
        fit_score(x, y, weight, .01, 42, 2, .03, role='test')
    model = fit_score(x, y, weight, .01, 42, 4, .03, role='score_fit')
    assert np.asarray(model['weights']).shape == (3, 10)
    assert model['parameter_count'] == 30
    assert model['loss_history'][-1] < model['loss_history'][0]


def test_cost_counts_rejected_inputs_and_terminal_head():
    from ferc_tinyml.p11_scoring import total_cost_metrics
    m = total_cost_metrics([10, 30], [1, 2], 9, [True, False], [True, False])
    assert m['total_macs'] == 61
    assert m['correct_acceptance'] == .5
    assert m['correct_acceptance_efficiency'] == pytest.approx(1 / 61)


def test_factorial_interaction_is_not_marginal_difference():
    from ferc_tinyml.p11_scoring import factorial_contrasts
    result = factorial_contrasts(dict(F1=1., F2=3., F3=4., F4=5.))
    assert result == dict(score_old_route=2., route_old_score=3., score_new_route=1., route_new_score=2., interaction=-1.)
    assert factorial_contrasts(dict(F1=None, F2=3., F3=4., F4=5.))['interaction'] is None


def test_all_candidate_counts_do_not_override_first_failure():
    from ferc_tinyml.p11_scoring import cic_audit
    scores = np.r_[np.full(10, .1), np.full(100, .5)]
    errors = np.r_[np.ones(10), np.zeros(100)]
    result = cic_audit(scores, errors, [.1, .5], .1, .05)
    assert result['certificate']['null']
    assert result['candidates'][0]['sequence_evaluated']
    assert not result['candidates'][1]['sequence_evaluated']
    assert result['certificate']['evaluated_candidates'] == 1


def test_selection_role_cannot_be_calibration_or_test():
    from ferc_tinyml.p11_scoring import select_family
    rows = [dict(variant='F1', feasible=True, nonnull=True, correct_acceptance=.5, efficiency=.01, p95_macs=30)]
    assert select_family(rows, role='model_select') == 'F1'
    with pytest.raises(ValueError, match='model_select'): select_family(rows, role='cic_cal')


def test_archived_windows_path_keys_are_read_without_rewriting_manifest(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_p11 import artifact_entry
    manifest = {'raw_artifacts': {r'results\old\run': {'file': 'digest'}}}
    assert artifact_entry(manifest, 'results/old/run') == {'file': 'digest'}
    assert list(manifest['raw_artifacts']) == [r'results\old\run']


def test_calibration_rejects_weakened_or_changed_frozen_configuration(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_p11 import require_frozen_config, CONFIG, read_json, sha256
    config = read_json(CONFIG)
    require_frozen_config(config, sha256(CONFIG))
    with pytest.raises(ValueError): require_frozen_config(dict(config, risk=.2, delta=.2), sha256(CONFIG))
    with pytest.raises(ValueError): require_frozen_config(config, '0' * 64)


def test_later_partial_artifacts_block_new_training_and_calibration(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_p11 import stage_preflight
    (tmp_path / 'routes.npz').touch()
    for stage in ('develop', 'calibrate', 'evaluate'):
        with pytest.raises(FileExistsError): stage_preflight(tmp_path, stage)


def test_common_budget_below_first_exit_cost_is_explicitly_infeasible():
    from ferc_tinyml.p11_scoring import budget_feasibility
    assert not budget_feasibility(19, 22, 40)['feasible']
    assert budget_feasibility(22, 22, 22)['feasible']
    assert budget_feasibility(30, 22, 40)['feasible']


def test_joint_report_uses_frozen_thinning_and_joint_feasibility(monkeypatch):
    from pathlib import Path
    import pandas as pd
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from build_p11_report import matching_development_summary
    frame = pd.DataFrame(dict(development_acceptance=[.8, .3], thinning=[.625, 0.],
                              matched=[True, True], feasible_joint=[True, False]))
    acceptance, count = matching_development_summary(frame, 'joint_risk_acceptance')
    assert acceptance == pytest.approx(.25)
    assert count == 1  # A risk-feasible gate need not satisfy joint acceptance.


def test_single_seed_statistical_uncertainty_stays_undefined(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from build_p11_report import statistics
    result = statistics([.2, np.nan])
    assert result['total_n'] == 2 and result['valid_n'] == 1
    assert result['mean'] == .2
    assert result['std'] is None and result['ci_low'] is None and result['ci_high'] is None
