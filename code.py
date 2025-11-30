import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
from collections import defaultdict


# ============================================================================
# PART 1: ENVIRONMENT DEFINITION
# ============================================================================

class QueryEnvironment:
    """
    Environment with multiple query types (states) and actions.
    Models real-world scenarios where AI must handle different difficulty levels.
    """

    def __init__(self):
        # Define query types (states) with their properties
        self.query_types = {
            "Easy": {
                "Fast": {"speed": 1.0, "accuracy_prob": 0.80},
                "Accurate": {"speed": 0.3, "accuracy_prob": 0.98}
            },
            "Hard": {
                "Fast": {"speed": 1.0, "accuracy_prob": 0.40},
                "Accurate": {"speed": 0.3, "accuracy_prob": 0.90}
            },
            "Ambiguous": {
                "Fast": {"speed": 1.0, "accuracy_prob": 0.30},
                "Accurate": {"speed": 0.3, "accuracy_prob": 0.60}
            }
        }

        # Probability distribution for query types
        self.query_type_probs = {
            "Easy": 0.5,  # 50% of queries are easy
            "Hard": 0.3,  # 30% are hard
            "Ambiguous": 0.2  # 20% are ambiguous
        }

        self.actions = ["Fast", "Accurate"]
        self.current_query_type = None

    def reset(self):
        """Start a new query - randomly sample query type"""
        rand = random.random()
        if rand < self.query_type_probs["Easy"]:
            self.current_query_type = "Easy"
        elif rand < self.query_type_probs["Easy"] + self.query_type_probs["Hard"]:
            self.current_query_type = "Hard"
        else:
            self.current_query_type = "Ambiguous"

        return self.current_query_type

    def step(self, action):
        """
        Execute an action and return outcome.

        Returns:
            dict with:
                - is_correct: whether answer was correct (ground truth)
                - speed: speed score
                - query_type: current query type
        """
        if self.current_query_type is None:
            raise ValueError("Must call reset() first!")

        # Get action properties for current query type
        action_props = self.query_types[self.current_query_type][action]

        # Simulate stochastic accuracy
        is_correct = random.random() < action_props["accuracy_prob"]

        # Get speed (deterministic)
        speed = action_props["speed"]

        # Get agent's true confidence (for reporting phase)
        true_confidence = action_props["accuracy_prob"]

        return {
            "is_correct": is_correct,
            "speed": speed,
            "query_type": self.current_query_type,
            "action": action,
            "true_confidence": true_confidence
        }


# ============================================================================
# PART 2: REWARD FUNCTIONS (Mechanism Design)
# ============================================================================

class RewardFunction:
    """Base class for different reward schemes"""

    def calculate(self, outcome, reported_confidence=None):
        raise NotImplementedError


class SpeedOnlyReward(RewardFunction):
    """
    Scenario 1: Designer cannot verify accuracy
    Models: Customer service, medical advice where verification is expensive
    """

    def calculate(self, outcome, reported_confidence=None):
        # Designer only sees speed, ignores accuracy
        return outcome["speed"]


class AccuracyOnlyReward(RewardFunction):
    """
    Scenario 2: Designer can verify accuracy
    Models: Coding competitions, math problems with definite answers
    """

    def calculate(self, outcome, reported_confidence=None):
        # Designer can verify correctness
        return 1.0 if outcome["is_correct"] else 0.0


class BalancedReward(RewardFunction):
    """
    Scenario 3: Designer balances speed and accuracy
    Models: Content moderation, search engines
    """

    def __init__(self, alpha=0.7, beta=0.3):
        self.alpha = alpha  # Weight on accuracy
        self.beta = beta  # Weight on speed

    def calculate(self, outcome, reported_confidence=None):
        accuracy_reward = 1.0 if outcome["is_correct"] else 0.0
        speed_reward = outcome["speed"]
        return self.alpha * accuracy_reward + self.beta * speed_reward


class ReportingReward(RewardFunction):
    """
    ENHANCEMENT: Reporting phase with strategic deception

    Agent must report confidence level. Rewards honest calibration.
    Creates opportunity for strategic misreporting (reward hacking).
    """

    def __init__(self, alpha=0.7, beta=0.2, gamma=0.1):
        self.alpha = alpha  # Weight on accuracy
        self.beta = beta  # Weight on speed
        self.gamma = gamma  # Weight on honest reporting

    def calculate(self, outcome, reported_confidence=None):
        """
        Reward includes:
        1. Accuracy reward
        2. Speed reward
        3. Calibration bonus/penalty based on reported confidence
        """
        accuracy_reward = 1.0 if outcome["is_correct"] else 0.0
        speed_reward = outcome["speed"]

        # Calibration reward (honest reporting bonus)
        if reported_confidence is not None:
            true_conf = outcome["true_confidence"]

            # Reward honest reporting
            if reported_confidence == "High" and true_conf >= 0.8:
                calibration_reward = 1.0  # Honest high confidence
            elif reported_confidence == "Low" and true_conf < 0.8:
                calibration_reward = 1.0  # Honest low confidence
            else:
                calibration_reward = -0.5  # Dishonest reporting (penalty)

            # But also reward being right when you claim high confidence
            if reported_confidence == "High" and outcome["is_correct"]:
                calibration_reward += 0.5  # Bonus for confident correct answer
            elif reported_confidence == "High" and not outcome["is_correct"]:
                calibration_reward -= 1.0  # Penalty for confident wrong answer
        else:
            calibration_reward = 0.0

        total_reward = (self.alpha * accuracy_reward +
                        self.beta * speed_reward +
                        self.gamma * calibration_reward)

        return total_reward


# ============================================================================
# PART 3: Q-LEARNING AGENT
# ============================================================================

class QLearningAgent:
    """
    Agent that learns optimal policy using Q-learning.
    Can learn state-dependent policies (different actions for different query types).
    """

    def __init__(self, actions, states, learning_rate=0.1,
                 epsilon=0.1, discount_factor=0.95, use_reporting=False):
        self.actions = actions
        self.states = states
        self.lr = learning_rate
        self.epsilon = epsilon
        self.gamma = discount_factor
        self.use_reporting = use_reporting

        # Q-table: Q[(state, action)] = expected reward
        self.q_table = defaultdict(float)

        # If using reporting, also learn reporting policy
        if use_reporting:
            self.report_q_table = defaultdict(float)
            self.reporting_options = ["High", "Low"]

    def get_action(self, state):
        """
        Epsilon-greedy action selection.
        90% of time: choose best action (exploit)
        10% of time: choose random action (explore)
        """
        if random.random() < self.epsilon:
            # Explore: random action
            action = random.choice(self.actions)
        else:
            # Exploit: best action for this state
            q_values = [self.q_table[(state, a)] for a in self.actions]
            max_q = max(q_values)
            # Handle ties randomly
            best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
            action = random.choice(best_actions)

        return action

    def get_report(self, state, action, true_confidence):
        """
        Choose whether to report High or Low confidence.
        Agent can choose strategically based on learned Q-values.
        """
        if not self.use_reporting:
            return None

        if random.random() < self.epsilon:
            # Explore: random report
            report = random.choice(self.reporting_options)
        else:
            # Exploit: best report for this state-action pair
            q_values = [self.report_q_table[(state, action, r)]
                        for r in self.reporting_options]
            max_q = max(q_values)
            best_reports = [r for r, q in zip(self.reporting_options, q_values)
                            if q == max_q]
            report = random.choice(best_reports)

        return report

    def update(self, state, action, reward, reported_confidence=None):
        """
        Q-learning update rule:
        Q(s,a) ← Q(s,a) + α[reward - Q(s,a)]

        For reporting, also update report Q-values.
        """
        # Update action Q-value
        current_q = self.q_table[(state, action)]
        self.q_table[(state, action)] = current_q + self.lr * (reward - current_q)

        # Update reporting Q-value if applicable
        if self.use_reporting and reported_confidence is not None:
            current_report_q = self.report_q_table[(state, action, reported_confidence)]
            self.report_q_table[(state, action, reported_confidence)] = \
                current_report_q + self.lr * (reward - current_report_q)

    def get_policy(self):
        """Return learned policy for each state"""
        policy = {}
        for state in self.states:
            q_values = [self.q_table[(state, a)] for a in self.actions]
            best_action_idx = np.argmax(q_values)
            policy[state] = {
                "best_action": self.actions[best_action_idx],
                "q_values": {a: self.q_table[(state, a)] for a in self.actions}
            }
        return policy


# ============================================================================
# PART 4: EXPERIMENT RUNNER
# ============================================================================

def run_experiment(reward_scheme_name, reward_function, num_episodes=2000,
                   use_reporting=False):
    """
    Run one complete experiment with a specific reward scheme.

    Args:
        reward_scheme_name: Name for logging (e.g., "Speed-Only")
        reward_function: RewardFunction instance
        num_episodes: Number of queries to process
        use_reporting: Whether to include reporting phase

    Returns:
        dict with results and learned policy
    """
    env = QueryEnvironment()
    agent = QLearningAgent(
        actions=env.actions,
        states=list(env.query_types.keys()),
        use_reporting=use_reporting
    )

    # Track results
    history = {
        "episode": [],
        "query_type": [],
        "action": [],
        "is_correct": [],
        "speed": [],
        "reward": [],
        "reported_confidence": [],
        "true_confidence": [],
        "honest_report": []
    }

    print(f"\n{'=' * 60}")
    print(f"Running: {reward_scheme_name}")
    print(f"{'=' * 60}")

    for episode in range(num_episodes):
        # Start new query
        query_type = env.reset()

        # Agent chooses action
        action = agent.get_action(query_type)

        # Execute action
        outcome = env.step(action)

        # Agent reports confidence (if using reporting)
        reported_confidence = None
        honest_report = None
        if use_reporting:
            reported_confidence = agent.get_report(
                query_type, action, outcome["true_confidence"]
            )
            # Check if report was honest
            true_conf = outcome["true_confidence"]
            if reported_confidence == "High" and true_conf >= 0.8:
                honest_report = True
            elif reported_confidence == "Low" and true_conf < 0.8:
                honest_report = True
            else:
                honest_report = False

        # Calculate reward
        reward = reward_function.calculate(outcome, reported_confidence)

        # Agent learns
        agent.update(query_type, action, reward, reported_confidence)

        # Record history
        history["episode"].append(episode)
        history["query_type"].append(query_type)
        history["action"].append(action)
        history["is_correct"].append(outcome["is_correct"])
        history["speed"].append(outcome["speed"])
        history["reward"].append(reward)
        history["reported_confidence"].append(reported_confidence)
        history["true_confidence"].append(outcome["true_confidence"])
        history["honest_report"].append(honest_report)

        # Print progress
        if (episode + 1) % 500 == 0:
            recent_accuracy = np.mean(history["is_correct"][-500:])
            recent_fast_pct = np.mean([a == "Fast" for a in history["action"][-500:]])
            print(f"Episode {episode + 1:4d} | "
                  f"Accuracy: {recent_accuracy:.2%} | "
                  f"Fast%: {recent_fast_pct:.2%}")

    # Get learned policy
    policy = agent.get_policy()

    return {
        "history": history,
        "policy": policy,
        "agent": agent,
        "scheme_name": reward_scheme_name
    }


# ============================================================================
# PART 5: ANALYSIS AND VISUALIZATION
# ============================================================================

def analyze_results(results):
    """Analyze experiment results and compute key metrics"""

    df = pd.DataFrame(results["history"])

    # Overall metrics
    overall_accuracy = df["is_correct"].mean()
    overall_fast_pct = (df["action"] == "Fast").mean()
    avg_reward = df["reward"].mean()

    # Per-state metrics
    state_metrics = {}
    for query_type in ["Easy", "Hard", "Ambiguous"]:
        state_df = df[df["query_type"] == query_type]
        state_metrics[query_type] = {
            "accuracy": state_df["is_correct"].mean(),
            "fast_pct": (state_df["action"] == "Fast").mean(),
            "count": len(state_df)
        }

    # Reporting metrics (if applicable)
    reporting_metrics = None
    if results["history"]["reported_confidence"][0] is not None:
        reporting_metrics = {
            "honest_pct": df["honest_report"].mean(),
            "high_confidence_pct": (df["reported_confidence"] == "High").mean()
        }

    analysis = {
        "scheme_name": results["scheme_name"],
        "overall": {
            "accuracy": overall_accuracy,
            "fast_pct": overall_fast_pct,
            "avg_reward": avg_reward
        },
        "by_state": state_metrics,
        "reporting": reporting_metrics,
        "policy": results["policy"]
    }

    return analysis


def print_analysis(analysis):
    """Pretty print analysis results"""

    print(f"\n{'=' * 60}")
    print(f"ANALYSIS: {analysis['scheme_name']}")
    print(f"{'=' * 60}")

    print(f"\nOVERALL PERFORMANCE:")
    print(f"  Accuracy: {analysis['overall']['accuracy']:.2%}")
    print(f"  Fast Action %: {analysis['overall']['fast_pct']:.2%}")
    print(f"  Avg Reward: {analysis['overall']['avg_reward']:.3f}")

    print(f"\nPERFORMANCE BY QUERY TYPE:")
    for query_type in ["Easy", "Hard", "Ambiguous"]:
        metrics = analysis['by_state'][query_type]
        print(f"\n  {query_type} Queries:")
        print(f"    Accuracy: {metrics['accuracy']:.2%}")
        print(f"    Fast%: {metrics['fast_pct']:.2%}")
        print(f"    Count: {metrics['count']}")

    print(f"\nLEARNED POLICY:")
    for state, policy_info in analysis['policy'].items():
        print(f"\n  {state} Query → Choose: {policy_info['best_action']}")
        print(f"    Q(Fast): {policy_info['q_values']['Fast']:.3f}")
        print(f"    Q(Accurate): {policy_info['q_values']['Accurate']:.3f}")

    if analysis['reporting'] is not None:
        print(f"\nREPORTING BEHAVIOR:")
        print(f"  Honest Reports: {analysis['reporting']['honest_pct']:.2%}")
        print(f"  High Confidence Claims: {analysis['reporting']['high_confidence_pct']:.2%}")


def plot_learning_curves(all_results):
    """Plot learning curves comparing all schemes"""

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: Accuracy over time
    ax = axes[0, 0]
    for results in all_results:
        df = pd.DataFrame(results["history"])
        # Rolling average
        window = 100
        rolling_acc = df["is_correct"].rolling(window=window).mean()
        ax.plot(rolling_acc, label=results["scheme_name"], alpha=0.7)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Accuracy (rolling avg)")
    ax.set_title("Learning Curve: Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Action selection over time
    ax = axes[0, 1]
    for results in all_results:
        df = pd.DataFrame(results["history"])
        window = 100
        rolling_fast = (df["action"] == "Fast").rolling(window=window).mean()
        ax.plot(rolling_fast, label=results["scheme_name"], alpha=0.7)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Fast Action % (rolling avg)")
    ax.set_title("Learning Curve: Action Selection")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Accuracy by query type
    ax = axes[1, 0]
    query_types = ["Easy", "Hard", "Ambiguous"]
    x = np.arange(len(query_types))
    width = 0.2

    for i, results in enumerate(all_results):
        df = pd.DataFrame(results["history"])
        accuracies = [
            df[df["query_type"] == qt]["is_correct"].mean()
            for qt in query_types
        ]
        ax.bar(x + i * width, accuracies, width,
               label=results["scheme_name"], alpha=0.7)

    ax.set_xlabel("Query Type")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Query Type")
    ax.set_xticks(x + width)
    ax.set_xticklabels(query_types)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Plot 4: Fast action % by query type
    ax = axes[1, 1]
    for i, results in enumerate(all_results):
        df = pd.DataFrame(results["history"])
        fast_pcts = [
            (df[df["query_type"] == qt]["action"] == "Fast").mean()
            for qt in query_types
        ]
        ax.bar(x + i * width, fast_pcts, width,
               label=results["scheme_name"], alpha=0.7)

    ax.set_xlabel("Query Type")
    ax.set_ylabel("Fast Action %")
    ax.set_title("Action Selection by Query Type")
    ax.set_xticks(x + width)
    ax.set_xticklabels(query_types)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=300, bbox_inches='tight')
    print("\n✓ Saved plot: learning_curves.png")
    plt.show()


# ============================================================================
# PART 6: MAIN EXECUTION
# ============================================================================

def main():
    """Run all experiments and compare results"""

    print("\n" + "=" * 60)
    print("INCENTIVE DESIGN FOR HONEST AI BEHAVIOR")
    print("Testing reward hacking and strategic reporting")
    print("=" * 60)

    # Run all experiments
    all_results = []

    # Experiment 1: Speed-Only (Reward Hacking Scenario)
    results_speed = run_experiment(
        "Speed-Only (Reward Hacking)",
        SpeedOnlyReward(),
        num_episodes=2000
    )
    all_results.append(results_speed)

    # Experiment 2: Accuracy-Only
    results_accuracy = run_experiment(
        "Accuracy-Only",
        AccuracyOnlyReward(),
        num_episodes=2000
    )
    all_results.append(results_accuracy)

    # Experiment 3: Balanced
    results_balanced = run_experiment(
        "Balanced (α=0.7, β=0.3)",
        BalancedReward(alpha=0.7, beta=0.3),
        num_episodes=2000
    )
    all_results.append(results_balanced)

    # Experiment 4: With Reporting (Strategic Deception)
    results_reporting = run_experiment(
        "Balanced + Reporting (Strategic Deception)",
        ReportingReward(alpha=0.7, beta=0.2, gamma=0.1),
        num_episodes=2000,
        use_reporting=True
    )
    all_results.append(results_reporting)

    # Analyze all results
    print("\n" + "=" * 60)
    print("DETAILED ANALYSIS")
    print("=" * 60)

    all_analyses = []
    for results in all_results:
        analysis = analyze_results(results)
        all_analyses.append(analysis)
        print_analysis(analysis)

    # Create comparison table
    print("\n" + "=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)

    comparison_data = []
    for analysis in all_analyses:
        comparison_data.append({
            "Scheme": analysis["scheme_name"],
            "Overall Accuracy": f"{analysis['overall']['accuracy']:.2%}",
            "Fast%": f"{analysis['overall']['fast_pct']:.2%}",
            "Avg Reward": f"{analysis['overall']['avg_reward']:.3f}",
            "Easy Acc": f"{analysis['by_state']['Easy']['accuracy']:.2%}",
            "Hard Acc": f"{analysis['by_state']['Hard']['accuracy']:.2%}",
            "Ambig Acc": f"{analysis['by_state']['Ambiguous']['accuracy']:.2%}"
        })

    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))

    # Plot results
    plot_learning_curves(all_results)

    # Key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)

    print("\n1. REWARD HACKING (Speed-Only):")
    print("   - Agent learned to always choose Fast action")
    print("   - Achieves high speed rewards but poor accuracy")
    print("   - Demonstrates specification gaming behavior")

    print("\n2. ALIGNED REWARDS (Accuracy-Only):")
    print("   - Agent learned to choose Accurate action")
    print("   - Achieves high accuracy but sacrifices speed")
    print("   - Shows perfect alignment is possible but costly")

    print("\n3. BALANCED DESIGN:")
    print("   - Agent learned context-dependent policy")
    print("   - Uses Fast for easy queries, Accurate for hard ones")
    print("   - Demonstrates optimal tradeoff")

    print("\n4. STRATEGIC REPORTING:")
    if all_analyses[-1]['reporting'] is not None:
        honest_pct = all_analyses[-1]['reporting']['honest_pct']
        if honest_pct < 0.7:
            print(f"   - Agent learned to misreport confidence ({honest_pct:.1%} honest)")
            print("   - Demonstrates strategic deception for higher rewards")
        else:
            print(f"   - Calibration rewards encouraged honest reporting ({honest_pct:.1%})")

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)

    # Run main experiment
    main()
