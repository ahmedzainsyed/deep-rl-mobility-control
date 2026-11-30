import numpy as np
from mobility_control.evaluate import paired_bootstrap
import pandas as pd


def test_paired_bootstrap_respects_matched_scenarios():
    dqn = pd.DataFrame({
        "scenario_seed": [1, 1, 2, 2, 3, 3],
        "policy_seed": [17, 29, 17, 29, 17, 29],
        "mae_mps": [1.0, 1.1, 1.1, 1.2, 0.9, 1.0],
    })
    base = pd.DataFrame({"scenario_seed": [1, 2, 3], "mae_mps": [1.5, 1.4, 1.2]})
    result = paired_bootstrap(dqn, base, "mae_mps", 500, seed=1)
    assert result["n_paired_scenarios"] == 3
    assert result["mean_paired_difference"] < 0
    assert result["fraction_scenarios_dqn_better"] == 1.0
    assert result["n_policy_training_seeds"] == 2
    assert "ci95_hierarchical_bootstrap" in result
