import numpy as np

from src.models.rl_mitigator import LinUCBMitigator


def test_linucb_learns_to_block_attacks_and_allow_normal():
    rng = np.random.default_rng(0)
    agent = LinUCBMitigator(n_features=3, alpha=0.3)
    for _ in range(400):
        attack = rng.random() < 0.5
        ctx = np.array([1.0, 1.0 if attack else 0.0, 0.0])
        action, _ = agent.select_action(ctx)
        agent.update(action, ctx, agent.compute_reward(action, int(attack), "ddos" if attack else "normal"))
    assert agent.select_action(np.array([1.0, 1.0, 0.0]))[0] in (2, 3)
    assert agent.select_action(np.array([1.0, 0.0, 0.0]))[0] == 0


def test_reward_function_semantics():
    assert LinUCBMitigator.compute_reward(0, 0, "normal") == 1.0
    assert LinUCBMitigator.compute_reward(3, 0, "black_friday") < 0  # blocking legit traffic is punished
    assert LinUCBMitigator.compute_reward(3, 1, "ddos") > 0
    assert LinUCBMitigator.compute_reward(0, 1, "ddos") < 0  # allowing an attack is punished


def test_state_roundtrip_preserves_policy():
    agent = LinUCBMitigator(n_features=3, alpha=0.4)
    ctx = np.array([1.0, 0.5, 0.2])
    for _ in range(20):
        agent.update(2, ctx, 1.5)
    clone = LinUCBMitigator.from_dict(agent.to_dict())
    assert clone.cumulative_reward == agent.cumulative_reward
    assert clone.select_action(ctx) == agent.select_action(ctx)
