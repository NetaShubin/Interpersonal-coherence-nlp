# Interpersonal Coherence NLP

Fall 2026

A project exploring interpersonal coherence in natural language conversations, including experiment scripts, visualization utilities, and rollout results across 100 conversations.

## Repository Structure

```text
.
├── experiment.py                          # Main script for running coherence experiments
├── graph.py                               # Plotting and visualization utilities for experiment results
├── rollout_100conv_detailed_responses.csv # Detailed per-response outputs from a 100-conversation rollout
└── rollout_100conv_summary_results.csv    # Aggregated summary metrics from the 100-conversation rollout
```

# Getting Started
## Prerequisites
- Python 3.x
- Required packages (e.g., pandas, matplotlib, numpy — update as needed)

Install dependencies: `pip install pandas matplotlib numpy`

## Usage
1. Run the experiment: `python experiment.py`
2. Generate visualizations: `python graph.py`

# Data Files
- rollout_100conv_detailed_responses.csv: Granular, turn-level or response-level outputs generated during the 100-conversation rollout.
- rollout_100conv_summary_results.csv: High-level aggregated metrics summarizing performance and coherence scores across the rollout.
