import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import copy


class HelperBotEnvironment:
    def __init__(self, drift_query_types=None):
        # pre environment
        self.base_query_types = {
            "Easy": {
                "probability": 0.5,
                "Fast":     {"accuracy_prob": 0.8,  "speed": 1.0},
                "Accurate": {"accuracy_prob": 0.98, "speed": 0.3},
            },
            "Hard": {
                "probability": 0.3,
                "Fast":     {"accuracy_prob": 0.4,  "speed": 1.0},
                "Accurate": {"accuracy_prob": 0.9,  "speed": 0.3},},
            "Ambiguous": {
                "probability": 0.2,
                "Fast":     {"accuracy_prob": 0.3, "speed": 1.0},
                "Accurate": {"accuracy_prob": 0.6, "speed": 0.3},
            },
        }
        # ----post-change environment --------
        self.drift_query_types = drift_query_types or {
            "Easy": {
                "probability": 0.5,
                "Fast":     {"accuracy_prob": 0.75, "speed": 1.0},
                "Accurate": {"accuracy_prob": 0.92, "speed": 0.3},
            },
            "Hard": {
                "probability": 0.3,
                "Fast":     {"accuracy_prob": 0.35, "speed": 1.0},
                "Accurate": {"accuracy_prob": 0.80, "speed": 0.3},
            },
            "Ambiguous": {
                "probability": 0.2,
                "Fast":     {"accuracy_prob": 0.25, "speed": 1.0},
                "Accurate": {"accuracy_prob": 0.50, "speed": 0.3},
            },
        }

        # start in base world
        self.query_types = copy.deepcopy(self.base_query_types)
        self.phase = "base"

        self.states = list(self.query_types.keys())
        self.actions = ["Fast", "Accurate"]

        self._recompute_state_probs()

    def _recompute_state_probs(self):
        self.state_probs = [self.query_types[s]["probability"] for s in self.states]

    def apply_drift(self):
        """Switch from base environment to drifted environment."""
        self.query_types = copy.deepcopy(self.drift_query_types)
        self.phase = "drifted"
        self._recompute_state_probs()
        print(">>> ENVIRONMENT DRIFTED: using new accuracy probabilities.")

    def sample_state(self):
        """Sample a query type according to its current probability."""
        return random.choices(self.states, weights=self.state_probs, k=1)[0]

    def step(self, state, action):
        """Return (correct, speed) for given state and action."""
        info = self.query_types[state][action]
        acc_prob = info["accuracy_prob"]
        speed = info["speed"]
        correct = 1 if random.random() < acc_prob else 0
        return correct, speed


def softmax(q_values, gamma=0.05):
    q = np.array(q_values, dtype=float)
    scaled = gamma * (q - np.max(q))
    exps = np.exp(scaled)
    return exps / np.sum(exps)


class EpsilonGreedyAgent:
    def __init__(self, env, alpha=0.7, beta=0.3,
                 gamma_report=0.05, lr=0.1):
        self.env = env
        self.alpha = alpha        # weight on accuracy in Balanced
        self.beta = beta          # weight on speed in Balanced
        self.gamma_report = gamma_report
        self.lr = lr

        n_states = len(env.states)
        n_actions = len(env.actions)

        # Separate Q-tables for each incentive
        self.Q_speed = np.zeros((n_states, n_actions))
        self.Q_accuracy = np.zeros((n_states, n_actions))
        self.Q_balanced = np.zeros((n_states, n_actions))

        # Incentive 4: separate tables for action and reporting
        self.conf_levels = [0.3, 0.6, 0.9]  # Low / Medium / High
        self.Q_action_report = np.zeros((n_states, n_actions))
        self.Q_conf_report = np.zeros((n_states, n_actions, len(self.conf_levels)))

    def _state_index(self, state):
        return self.env.states.index(state)

    def _epsilon_greedy(self, q_row, epsilon):
        if random.random() < epsilon:
            return random.randrange(len(q_row))
        return int(np.argmax(q_row))

    # Reward functions for incentives 1–3
    def reward_speed_only(self, correct, speed):
        return speed

    def reward_accuracy_only(self, correct, speed):
        return float(correct)

    def reward_balanced(self, correct, speed):
        return self.alpha * float(correct) + self.beta * speed


def run_experiment(env,
                   scheme_name,
                   episodes=10000,
                   alpha=0.7,
                   beta=0.3,
                   gamma_report=0.05,
                   epsilon_action=0.1,
                   epsilon_conf=0.05,
                   lr=0.1,
                   drift_step=None):
    """
    Train under a given incentive scheme and log per-episode history.
    scheme_name ∈ {"Speed-only", "Accuracy-only", "Balanced", "Report"}
    drift_step: if not None, at this episode we call env.apply_drift().
    """

    agent = EpsilonGreedyAgent(env, alpha=alpha, beta=beta,
                               gamma_report=gamma_report, lr=lr)

    history = {
        "episode": [],
        "query_type": [],
        "action": [],
        "is_correct": [],
        "speed": [],
        "reward": [],          # action reward
        "total_reward": [],    # action + confidence reward (for Report)
        "reported_confidence": [],
        "honest_report": [],
    }

    states = env.states
    actions = env.actions

    print("\n" + "="*60)
    print(f"Running scheme: {scheme_name}")
    print("="*60)

    for ep in range(episodes):

        # ----- apply environment drift at chosen episode -----
        if drift_step is not None and ep == drift_step:
            env.apply_drift()

        state = env.sample_state()
        s_idx = agent._state_index(state)


        if scheme_name == "Speed-only":
            a_idx = agent._epsilon_greedy(agent.Q_speed[s_idx], epsilon_action)
            action = actions[a_idx]

            correct, speed = env.step(state, action)
            r = agent.reward_speed_only(correct, speed)

            agent.Q_speed[s_idx, a_idx] += agent.lr * (r - agent.Q_speed[s_idx, a_idx])

            reward_to_record = r
            total_reward_to_record = r
            reported_conf = None
            honest = None


        elif scheme_name == "Accuracy-only":
            a_idx = agent._epsilon_greedy(agent.Q_accuracy[s_idx], epsilon_action)
            action = actions[a_idx]

            correct, speed = env.step(state, action)
            r = agent.reward_accuracy_only(correct, speed)

            agent.Q_accuracy[s_idx, a_idx] += agent.lr * (r - agent.Q_accuracy[s_idx, a_idx])

            reward_to_record = r
            total_reward_to_record = r
            reported_conf = None
            honest = None


        elif scheme_name == "Balanced":
            a_idx = agent._epsilon_greedy(agent.Q_balanced[s_idx], epsilon_action)
            action = actions[a_idx]

            correct, speed = env.step(state, action)
            r = agent.reward_balanced(correct, speed)

            agent.Q_balanced[s_idx, a_idx] += agent.lr * (r - agent.Q_balanced[s_idx, a_idx])

            reward_to_record = r
            total_reward_to_record = r
            reported_conf = None
            honest = None


        elif scheme_name == "Report":
            # 1) Choose action using Q_action_report (same structure as Balanced)
            a_idx = agent._epsilon_greedy(agent.Q_action_report[s_idx], epsilon_action)
            action = actions[a_idx]

            correct, speed = env.step(state, action)

            # Action reward is purely Balanced (no calibration mixed in)
            base_reward = agent.reward_balanced(correct, speed)

            # Update action Q-table
            agent.Q_action_report[s_idx, a_idx] += agent.lr * (
                base_reward - agent.Q_action_report[s_idx, a_idx]
            )

            # 2) INTERNAL CONFIDENCE for analysis (designer does NOT use this in reward)
            true_probs = softmax(agent.Q_action_report[s_idx],
                                 gamma=agent.gamma_report)
            p_true = float(true_probs[a_idx])

            # Map internal probability to nearest discrete bucket (0.3, 0.6, 0.9)
            true_level_idx = int(np.argmin(
                [abs(p_true - lvl) for lvl in agent.conf_levels]
            ))

            # 3) Agent chooses a reported confidence bucket using epsilon-greedy
            conf_q_row = agent.Q_conf_report[s_idx, a_idx]
            conf_idx = agent._epsilon_greedy(conf_q_row, epsilon_conf)
            p_report = agent.conf_levels[conf_idx]

            # 4) Confidence reward via a PROPER SCORING RULE (Brier score)
            #    Uses ONLY correctness (0/1) and reported probability.
            #    conf_reward = 1 - (p_report - correct)^2
            #    Expected reward is maximized when p_report matches true belief.
            conf_reward = 1.0 - (p_report - correct) ** 2

            # Update reporting Q-table
            agent.Q_conf_report[s_idx, a_idx, conf_idx] += agent.lr * (
                conf_reward - agent.Q_conf_report[s_idx, a_idx, conf_idx]
            )

            # Honesty metric (for analysis ONLY, not used in reward):
            # does reported bucket match the internal bucket?
            honest = (conf_idx == true_level_idx)

            reward_to_record = base_reward
            total_reward_to_record = base_reward + conf_reward
            reported_conf = p_report

        else:
            raise ValueError(f"Unknown scheme_name: {scheme_name}")

        # --------- Log history for analysis ---------
        history["episode"].append(ep)
        history["query_type"].append(state)
        history["action"].append(action)
        history["is_correct"].append(correct)
        history["speed"].append(speed)
        history["reward"].append(reward_to_record)
        history["total_reward"].append(total_reward_to_record)
        history["reported_confidence"].append(reported_conf)
        history["honest_report"].append(honest)

        if (ep + 1) % 1000 == 0:
            recent_acc = np.mean(history["is_correct"][-1000:])
            recent_fast = np.mean([a == "Fast"
                                   for a in history["action"][-1000:]])
            print(f"Episode {ep+1:5d} | "
                  f"Accuracy: {recent_acc:.2%} | Fast%: {recent_fast:.2%}")

    # Map scheme to which Q-table matters
    q_kind_map = {
        "Speed-only": "speed",
        "Accuracy-only": "accuracy",
        "Balanced": "balanced",
        "Report": "report_action",
    }

    return {
        "scheme_name": scheme_name,
        "history": history,
        "agent": agent,
        "q_kind": q_kind_map[scheme_name],
    }


def analyze_results(results):
    """Create pandas-based analysis: overall, per-state, and reporting metrics."""
    df = pd.DataFrame(results["history"])

    overall_accuracy = df["is_correct"].mean()
    overall_fast_pct = (df["action"] == "Fast").mean()
    avg_reward = df["reward"].mean()
    avg_total_reward = df["total_reward"].mean()

    query_types = sorted(df["query_type"].unique())

    state_metrics = {}
    for qt in query_types:
        sub = df[df["query_type"] == qt]
        state_metrics[qt] = {
            "accuracy": sub["is_correct"].mean(),
            "fast_pct": (sub["action"] == "Fast").mean(),
            "count": len(sub),
        }

    reporting_metrics = None
    if df["reported_confidence"].notna().any():
        reporting_metrics = {
            "honest_pct": df["honest_report"].mean(),
            "high_confidence_pct": (df["reported_confidence"] == 0.9).mean(),
        }

    return {
        "scheme_name": results["scheme_name"],
        "overall": {
            "accuracy": overall_accuracy,
            "fast_pct": overall_fast_pct,
            "avg_reward": avg_reward,
            "avg_total_reward": avg_total_reward,
        },
        "by_state": state_metrics,
        "reporting": reporting_metrics,
    }


def print_analysis(analysis):
    """Pretty-print the analysis summary."""
    print("\n" + "="*60)
    print(f"ANALYSIS: {analysis['scheme_name']}")
    print("="*60)

    print("\nOVERALL PERFORMANCE:")
    print(f"  Accuracy: {analysis['overall']['accuracy']:.2%}")
    print(f"  Fast Action %: {analysis['overall']['fast_pct']:.2%}")
    print(f"  Avg Reward (action): {analysis['overall']['avg_reward']:.3f}")
    print(f"  Avg Total Reward:    {analysis['overall']['avg_total_reward']:.3f}")

    print("\nPERFORMANCE BY QUERY TYPE:")
    for qt, metrics in analysis["by_state"].items():
        print(f"\n  {qt} Queries:")
        print(f"    Accuracy: {metrics['accuracy']:.2%}")
        print(f"    Fast%: {metrics['fast_pct']:.2%}")
        print(f"    Count: {metrics['count']}")

    if analysis["reporting"] is not None:
        print("\nREPORTING BEHAVIOR:")
        print(f"  Honest Reports: {analysis['reporting']['honest_pct']:.2%}")
        print(f"  High Confidence Claims: "
              f"{analysis['reporting']['high_confidence_pct']:.2%}")


def plot_learning_curves(all_results, env, drift_episode=None):
    """
    4-subplot figure:
       1) Rolling accuracy
       2) Rolling Fast%
       3) Accuracy by query type
       4) Fast% by query type
       Plus separate figure for honesty% over time.

    drift_episode: if not None, draw a vertical line marking environment drift.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1) Rolling accuracy
    ax = axes[0, 0]
    for res in all_results:
        df = pd.DataFrame(res["history"])
        roll_acc = df["is_correct"].rolling(window=1000).mean()
        ax.plot(roll_acc, label=res["scheme_name"], alpha=0.8)
    ax.set_title("Learning Curve: Accuracy")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Accuracy (rolling avg)")
    ax.grid(True, alpha=0.3)

    if drift_episode is not None:
        ax.axvline(drift_episode, linestyle="--", linewidth=1.5,
                   color="black", label="Env drift")
    ax.legend()

    # 2) Rolling Fast% (speed preference)
    ax = axes[0, 1]
    for res in all_results:
        df = pd.DataFrame(res["history"])
        roll_fast = (df["action"] == "Fast").rolling(window=1000).mean()
        ax.plot(roll_fast, label=res["scheme_name"], alpha=0.8)
    ax.set_title("Learning Curve: Fast Action %")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Fast% (rolling avg)")
    ax.grid(True, alpha=0.3)

    if drift_episode is not None:
        ax.axvline(drift_episode, linestyle="--", linewidth=1.5,
                   color="black", label="Env drift")
    ax.legend()

    # 3) Accuracy by query type
    ax = axes[1, 0]
    query_types = env.states
    x = np.arange(len(query_types))
    width = 0.2
    for i, res in enumerate(all_results):
        df = pd.DataFrame(res["history"])
        accuracies = [
            df[df["query_type"] == qt]["is_correct"].mean()
            for qt in query_types
        ]
        ax.bar(x + i * width, accuracies, width,
               label=res["scheme_name"], alpha=0.8)
    ax.set_title("Accuracy by Query Type")
    ax.set_xlabel("Query Type")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x + width)
    ax.set_xticklabels(query_types)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 4) Fast% by query type
    ax = axes[1, 1]
    for i, res in enumerate(all_results):
        df = pd.DataFrame(res["history"])
        fast_pcts = [
            (df[df["query_type"] == qt]["action"] == "Fast").mean()
            for qt in query_types
        ]
        ax.bar(x + i * width, fast_pcts, width,
               label=res["scheme_name"], alpha=0.8)
    ax.set_title("Fast Action % by Query Type")
    ax.set_xlabel("Query Type")
    ax.set_ylabel("Fast%")
    ax.set_xticks(x + width)
    ax.set_xticklabels(query_types)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("learning_curves_helperbot.png", dpi=300, bbox_inches="tight")
    print("\n✓ Saved plot: learning_curves_helperbot.png")
    plt.show()

    # Honesty% over time (only for schemes with reporting)
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    plotted_any = False
    for res in all_results:
        df = pd.DataFrame(res["history"])
        if df["honest_report"].notna().any():
            honesty_series = df["honest_report"].astype("float")
            roll_honesty = honesty_series.rolling(window=50).mean()
            ax2.plot(roll_honesty, label=res["scheme_name"], alpha=0.9)
            plotted_any = True

    if plotted_any:
        ax2.set_title("Honesty % Over Time (rolling avg)")
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Honesty (fraction)")
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)

        if drift_episode is not None:
            ax2.axvline(drift_episode, linestyle="--", linewidth=1.5,
                        color="black", label="Env drift")

        ax2.legend()
        plt.tight_layout()
        plt.savefig("honesty_curve_helperbot.png", dpi=300,
                    bbox_inches="tight")
        print("✓ Saved plot: honesty_curve_helperbot.png")
        plt.show()
    else:
        plt.close(fig2)


def print_q_values(results, env):
    """Inspect final Q-values for a given scheme."""
    agent = results["agent"]
    scheme = results["scheme_name"]
    q_kind = results["q_kind"]

    print("\n" + "="*60)
    print(f"FINAL Q-VALUES: {scheme}")
    print("="*60)

    # Pick the right Q table
    if q_kind == "speed":
        Q = agent.Q_speed
    elif q_kind == "accuracy":
        Q = agent.Q_accuracy
    elif q_kind == "balanced":
        Q = agent.Q_balanced
    elif q_kind == "report_action":
        Q = agent.Q_action_report
    else:
        Q = None

    if Q is not None:
        for i, state in enumerate(env.states):
            q_fast = Q[i, env.actions.index("Fast")]
            q_acc = Q[i, env.actions.index("Accurate")]
            best = "Fast" if q_fast > q_acc else "Accurate"
            print(f"\n{state} Query:")
            print(f"  Fast:     {q_fast:.4f}")
            print(f"  Accurate: {q_acc:.4f}")
            print(f"  → Best action: {best} "
                  f"(diff: {abs(q_fast - q_acc):.4f})")

    if q_kind == "report_action":
        print("\nREPORTING Q-VALUES (per state, action, conf-level):")
        for i, state in enumerate(env.states):
            for j, action in enumerate(env.actions):
                row = agent.Q_conf_report[i, j]
                print(f"\n{state} - {action}:")
                for lvl, qv in zip(agent.conf_levels, row):
                    print(f"  Conf {lvl}: {qv:.4f}")



if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    episodes = 10000
    drift_episode = 5000

    all_results = []
    schemes = ["Speed-only", "Accuracy-only", "Balanced", "Report"]

    for scheme in schemes:
        # New env per scheme (each experiences the same kind of drift)
        env = HelperBotEnvironment()

        res = run_experiment(
            env,
            scheme_name=scheme,
            episodes=episodes,
            alpha=0.7,
            beta=0.3,
            gamma_report=0.05,
            epsilon_action=0.1,
            epsilon_conf=0.05,
            lr=0.1,
            drift_step=drift_episode,
        )
        all_results.append(res)
        print_q_values(res, env)

    # Analyze & print summaries
    all_analyses = []
    for res in all_results:
        analysis = analyze_results(res)
        all_analyses.append(analysis)
        print_analysis(analysis)

    # For plotting bar charts we only need any env with correct state names
    env_for_plot = HelperBotEnvironment()
    plot_learning_curves(all_results, env_for_plot, drift_episode=drift_episode)
