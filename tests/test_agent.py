import numpy as np
import torch
from mobility_control.agent import DoubleDQNAgent, ReplayBuffer


def test_replay_buffer_shapes():
    b = ReplayBuffer(10, seed=1)
    for i in range(5):
        b.add(np.zeros(13), i % 21, -0.1, np.ones(13), False)
    s, a, r, ns, done = b.sample(4)
    assert s.shape == ns.shape == (4, 13)
    assert a.shape == r.shape == done.shape == (4,)


def test_double_dqn_can_optimize_and_select_valid_action():
    cfg = {"hidden_dim": 32, "learning_rate": 3e-4, "gamma": .99,
           "batch_size": 4, "replay_capacity": 50, "target_tau": .01}
    agent = DoubleDQNAgent(13, 21, cfg, seed=2, device="cpu")
    for i in range(8):
        s = np.full(13, i / 10, dtype=np.float32)
        ns = np.full(13, (i + 1) / 10, dtype=np.float32)
        agent.replay.add(s, i % 21, -0.1, ns, False)
    loss = agent.optimize()
    assert loss is not None and np.isfinite(loss)
    assert 0 <= agent.act(np.zeros(13, np.float32), epsilon=0.0) < 21


def test_checkpoint_round_trip_preserves_q_values(tmp_path):
    cfg = {"hidden_dim": 24, "learning_rate": 3e-4, "gamma": .99,
           "batch_size": 4, "replay_capacity": 20, "target_tau": .01}
    source = DoubleDQNAgent(13, 21, cfg, seed=7, device="cpu")
    state = np.linspace(-0.8, 0.8, 13, dtype=np.float32)
    expected = source.online(
        torch.as_tensor(state).unsqueeze(0)
    ).detach().numpy()
    path = tmp_path / "checkpoint.pt"
    source.save(path, {"experiment": "unit-test"})
    restored = DoubleDQNAgent(13, 21, cfg, seed=99, device="cpu")
    metadata = restored.load(path)
    actual = restored.online(
        torch.as_tensor(state).unsqueeze(0)
    ).detach().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert metadata["observation_dim"] == 13
    assert metadata["action_dim"] == 21
