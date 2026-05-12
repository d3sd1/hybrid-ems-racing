# Reproducibility Instructions

## Overview
Figure generation scripts for "Multi-Objective Hybrid Optimization for Racing Motorcycle Hybrid Powertrain Energy Management".

## Requirements
- Python 3.11+
- No GPU required (visualization only)

## Setup
```bash
python -m venv .venv
.venv/Scripts/activate  # Windows
# source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

## Run figure generation
```bash
python generate_figures.py
```

## Expected output
- `figures/fig_architecture.pdf`: System architecture diagram
- `figures/fig_pareto_front.pdf`: Pareto front (fuel vs lap time vs degradation)
- `figures/fig_convergence.pdf`: Hypervolume convergence curves (hybrid vs NSGA-II)
- `figures/fig_soc_trace.pdf`: Battery SOC trajectory comparison
- `figures/fig_sota_comparison.pdf`: State-of-the-art comparison bar chart
- `figures/fig_fpga_pipeline.pdf`: FPGA pipeline latency breakdown
- `results/figure_generation_summary.json`: Generation metadata

## Expected runtime
Approximately 3 seconds on any modern PC.

## Configuration
All parameters (paper data, figure style, seeds) are in `config.json`.
Seeds used: 42, 123, 456, 789, 1024.
