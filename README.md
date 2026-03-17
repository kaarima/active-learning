# Active Learning Pipeline for Small-Data Regression (Python Simulation)

## Problem statement
In many real systems, **labels are expensive**:
- lab measurements and experiments
- expert annotation (medicine, manufacturing QA)
- physical testing (robotics, materials)

When you only have a small labeled dataset, training a model and hoping for the best can be slow and data-inefficient. **Active learning** improves data efficiency by choosing *which* unlabeled points to label next.

## What this project does
This repository simulates an active learning loop for **1D regression**:
- Generate a synthetic regression dataset
- Start with a small **labeled** set + a larger **unlabeled pool**
- Train a **Gaussian Process (GP)** regression model
- Use **uncertainty sampling** (largest predictive std) to pick the next points to label
- Compare against a **random sampling** baseline
- Plot:
  - learning curves (MSE vs iterations)
  - final prediction + uncertainty for both strategies

## Project structure
```
active-learning/
  main.py      # experiment runner + plots
  dataset.py   # synthetic data + labeled/pool management
  model.py     # GP regression wrapper (mean + std)
  sampler.py   # uncertainty sampling + random baseline
  utils.py     # helpers (MSE, bounds)
  README.md
```

## Active learning in one paragraph
Active learning is a strategy for training models with minimal labels. Instead of labeling data uniformly at random, the model queries the most informative points—often those where it is **most uncertain**. Each new label reduces uncertainty and improves performance faster than random sampling.

## Why Gaussian Processes are convenient here
Gaussian Processes naturally provide:
- a prediction mean \( \mu(x) \)
- an uncertainty estimate \( \sigma(x) \)

That uncertainty is a direct signal for which points might teach the model the most.

## Sampling strategy
**Uncertainty sampling**:
1. predict on unlabeled pool
2. compute predictive std for each point
3. label the points with the largest std

Baseline:
- choose the next point(s) uniformly at random from the pool

## Requirements
```bash
pip install numpy matplotlib scikit-learn
```

## Run
From inside `active-learning/`:
```bash
python main.py
```

Try:
```bash
python main.py --iters 30 --init-labeled 6
python main.py --batch 3
python main.py --save outputs/al
```

## Limitations
- 1D regression is chosen for clear visualization; real problems are often high-dimensional
- Uncertainty sampling can oversample outliers if noise is high
- GP scaling is limited for very large datasets (kernel methods can be expensive)

## Future work
- Multi-dimensional active learning (2D/ND)
- Alternative models (Random Forest uncertainty, deep ensembles)
- More advanced acquisition functions (expected improvement, BALD, information gain)
- Real datasets (medical imaging, industrial inspection, robotics)

