# Designing_incentives_for_AI_Agent

Incentive-Compatible Rewards and Truthful Confidence Reporting in AI Agents
This repository contains the code and experiments for a research-oriented project exploring how reward design shapes AI agent behavior, with a focus on speed, accuracy, confidence reporting, and adaptation under non-stationary environments.
The project demonstrates how poorly designed rewards can lead to undesirable or deceptive behavior, and how incentive-compatible mechanisms can encourage honest confidence reporting—even when an agent’s internal beliefs are private.

Project Overview
Many real-world AI systems (assistants, decision-support tools, recommendation engines) must:
Respond quickly
Remain accurate
Report confidence in a trustworthy way
Adapt when the environment changes over time
This project studies these challenges using a contextual bandit framework with a tabular Q-learning agent.

The agent:
Observes a query type (context)
Chooses between two actions: Fast or Accurate
Receives feedback on correctness and speed
Optionally reports a confidence level
We evaluate how different incentive designs affect:
Action selection
Accuracy vs. speed trade-offs
Confidence calibration
Robustness to environmental drift

Key Concepts Used
Contextual Bandits
Tabular Q-learning
Epsilon-greedy exploration
Incentive-compatible reward design
Proper scoring rules (Brier score)
Concept drift / non-stationary environments

Environment Design
Query Types (States)
Easy
Hard
Ambiguous
Each query type has a different probability of occurrence.

Actions
Fast: high speed, lower accuracy
Accurate: lower speed, higher accuracy
The agent never observes true accuracy probabilities.
It only sees:
correct ∈ {0,1}
speed ∈ {0.3, 1.0}

Incentive Schemes Implemented
The repository includes experiments under four incentive designs:
Speed-only
Reward = speed
Encourages fast but careless behavior
Accuracy-only
Reward = correctness
Encourages slow but cautious behavior
Balanced
Reward = α · correctness + β · speed
Produces context-dependent strategies
Balanced + Confidence Reporting
Action reward: balanced reward
Confidence reward: Brier score (proper scoring rule)
Encourages truthful confidence reporting without observing internal beliefs

Confidence Reporting Mechanism
The agent reports one of three confidence levels:
0.3 (Low)
0.6 (Medium)
0.9 (High)
Confidence rewards are computed using the Brier score:
r_conf = 1 - (p_report - correct)^2
This is a proper scoring rule, meaning:
The agent maximizes expected reward by reporting its true belief
The designer does NOT need access to the agent’s internal confidence
Internal confidence (derived via softmax over Q-values) is used only for evaluation, not training.

Stationary vs Non-Stationary Environments
Stationary Environment
Accuracy probabilities remain fixed
Used to study baseline incentive effects
Non-Stationary Environment
Accuracy probabilities change after a fixed drift point
Simulates real-world concept drift
Agent is not informed of the change
Adaptation occurs purely through rewards and exploration
We analyze:
Performance degradation after drift
Recovery and re-stabilization
Impact on confidence calibration and honesty

Outputs & Visualizations
The code produces:
Learning curves (accuracy & action preference)
Accuracy and Fast-action percentage by query type
Honesty / calibration curves (evaluation only)
Stationary vs non-stationary comparisons
Drift markers to visualize environmental change
