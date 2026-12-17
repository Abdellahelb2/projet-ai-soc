"""Section 7.6: Tabular Q-learning Mini-RL agent for SOC alert triage."""

import numpy as np

SEVERITY_LEVELS = ("low", "medium", "high")
CONFIDENCE_LEVELS = ("low", "medium", "high")
COST_TIERS = ("low_cost", "high_cost")
ACTIONS = ("ignorer", "analyser", "escalader")


def discretize_state(severity: float, confidence: float, high_cost_asset: bool = False) -> tuple[int, int, int]:
    """Map continuous alert metrics to discrete (severity, confidence, cost_tier) state."""
    sev_idx = 2 if severity >= 0.75 else (1 if severity >= 0.45 else 0)
    conf_idx = 2 if confidence >= 0.80 else (1 if confidence >= 0.50 else 0)
    cost_idx = 1 if high_cost_asset else 0
    return (sev_idx, conf_idx, cost_idx)


def _state_index(state: tuple[int, int, int]) -> int:
    return state[0] * 6 + state[1] * 2 + state[2]


def _simulate_reward(is_attack: int, state: tuple[int, int, int], action: int) -> float:
    """Realistic SOC reward function balancing FN risk vs. escalation cost."""
    _, _, cost_idx = state
    esc_penalty = 2.0 if cost_idx == 1 else 1.0

    if is_attack == 1:
        if action == 2:      # escalader on true attack
            return 10.0 - esc_penalty
        if action == 1:      # analyser on true attack
            return 5.5
        return -12.0         # ignorer on true attack (expensive False Negative)
    else:
        if action == 0:      # ignorer on benign alert
            return 3.0
        if action == 1:      # analyser on benign alert
            return -1.0
        return -4.5 - esc_penalty  # escalader on benign alert (alert fatigue / FP cost)


def _baseline_policy(state: tuple[int, int, int]) -> int:
    """Naive severity-only baseline that ignores confidence and asset cost."""
    sev_idx, _, _ = state
    return sev_idx


def train_rl_triage_agent(
    episodes: int = 5000,
    eval_episodes: int = 600,
    random_state: int = 42,
) -> tuple[np.ndarray, dict]:
    """Train a tabular Q-learning agent and compare against a static rule policy."""
    rng = np.random.default_rng(random_state)
    q_table = np.zeros((18, len(ACTIONS)), dtype=float)
    visits = np.zeros((18, len(ACTIONS)), dtype=int)

    def sample_alert():
        is_attack = int(rng.random() < 0.45)
        if is_attack:
            sev = float(np.clip(rng.normal(0.68, 0.22), 0.10, 0.99))
            conf = float(np.clip(rng.normal(0.84, 0.14), 0.20, 0.99))
        else:
            sev = float(np.clip(rng.normal(0.42, 0.28), 0.05, 0.95))
            conf = float(np.clip(rng.normal(0.32, 0.16), 0.05, 0.85))
        high_cost = bool(rng.random() < 0.35)
        return is_attack, discretize_state(sev, conf, high_cost)

    for ep in range(episodes):
        eps = max(0.10, 0.50 * (1.0 - ep / episodes))
        is_attack, state = sample_alert()
        s_idx = _state_index(state)
        action = int(rng.integers(0, len(ACTIONS))) if rng.random() < eps else int(np.argmax(q_table[s_idx]))
        reward = _simulate_reward(is_attack, state, action)
        visits[s_idx, action] += 1
        alpha = 1.0 / visits[s_idx, action]
        q_table[s_idx, action] += alpha * (reward - q_table[s_idx, action])

    # Evaluate on fresh episodes against static baseline
    rl_rewards = []
    base_rewards = []
    rl_catches = 0
    base_catches = 0
    total_attacks = 0

    for _ in range(eval_episodes):
        is_attack, state = sample_alert()
        s_idx = _state_index(state)
        rl_act = int(np.argmax(q_table[s_idx]))
        base_act = _baseline_policy(state)
        rl_rewards.append(_simulate_reward(is_attack, state, rl_act))
        base_rewards.append(_simulate_reward(is_attack, state, base_act))
        if is_attack == 1:
            total_attacks += 1
            rl_catches += int(rl_act >= 1)
            base_catches += int(base_act >= 1)

    policy_summary = []
    for sev_i, sev_name in enumerate(SEVERITY_LEVELS):
        for conf_i, conf_name in enumerate(CONFIDENCE_LEVELS):
            for cost_i, cost_name in enumerate(COST_TIERS):
                s_idx = _state_index((sev_i, conf_i, cost_i))
                best_act = ACTIONS[int(np.argmax(q_table[s_idx]))]
                policy_summary.append({
                    "state": f"{sev_name}/{conf_name}/{cost_name}",
                    "recommended_action": best_act,
                    "q_values": [round(float(v), 2) for v in q_table[s_idx]],
                })

    summary = {
        "algorithm": "Tabular Q-Learning (18 discrete states, 3 actions)",
        "episodes_trained": episodes,
        "episodes_evaluated": eval_episodes,
        "rl_avg_reward": round(float(np.mean(rl_rewards)), 3),
        "baseline_avg_reward": round(float(np.mean(base_rewards)), 3),
        "rl_attack_catch_rate": round(rl_catches / max(total_attacks, 1), 4),
        "baseline_attack_catch_rate": round(base_catches / max(total_attacks, 1), 4),
        "sample_policy": policy_summary[:9],
    }
    return q_table, summary


def recommend_rl_action(
    q_table: np.ndarray,
    severity: float,
    confidence: float,
    high_cost_asset: bool = False,
) -> str:
    state = discretize_state(severity, confidence, high_cost_asset)
    return ACTIONS[int(np.argmax(q_table[_state_index(state)]))]
