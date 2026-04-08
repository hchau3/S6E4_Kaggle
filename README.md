# S6E4 LightGBM Irrigation Prediction

A Kaggle competition project for predicting irrigation needs using LightGBM with hyperparameter tuning via Optuna. Achieves 96% balanced accuracy score based on public leaderboard with extremly constrained resources: 1 efficiency core, 1 GB RAM, and under 1hr of runtime in a container. 

## Features

- **LightGBM Model**: Gradient boosting model with hyperparameter optimization
- **Class Imbalance Handling**: Weighted classification for imbalanced data
- **Hyperparameter Tuning**: Optuna-based hyperparameter optimization with pruning
- **Multiple Approaches**: Both formula-based and ML-based predictions
- **Exploratory Analysis**: Jupyter notebooks for EDA and data preparation

## Project Structure

```
.
├── train_lightgbm.py          # Main training script with hyperparameter tuning
├── formula.py                 # Formula-based classification
├── evaluate_formula.py        # Evaluation script
├── Data_prep.ipynb            # Data preparation notebook
├── EDA.ipynb                  # Exploratory data analysis
├── environment.yml            # Conda environment specification
├── Dockerfile                 # Production Docker image
├── docker compose.yml         # Docker Compose configuration
├── data/                      # Input data (not versioned, get from Kaggle S6E4 dataset)
├── results/                   # Model results and metrics
└── submissions/               # Submission files
```

## Quick Start with Docker

### Option 1: Using Docker Compose (Recommended)

**Build and run the model training:**

```bash
docker compose up
```

This will:
1. Build the Docker image from the Dockerfile
2. Mount your local data, results, and submissions directories
3. Run the training script with hyperparameter tuning

**Run a different command:**

```bash
# Run formula evaluation
docker compose run lightgbm python evaluate_formula.py

# Run Jupyter notebook
docker compose run lightgbm jupyter notebook --ip=0.0.0.0 --allow-root
```

**Access Jupyter (when running notebook):**

Find the URL in the terminal output and navigate to it in your browser.

### Option 2: Using Docker Directly

**Build the image:**

```bash
docker build -t s6e4-lightgbm .
```

**Run training:**

```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/submissions:/app/submissions \
  s6e4-lightgbm
```

**Run a specific script:**

```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  s6e4-lightgbm \
  python evaluate_formula.py
```

## Data Requirements

The `data/` directory should contain:
- `train.csv` - Training dataset with features and target
- `test.csv` - Test dataset for predictions

## Environment Setup (Local Development)

Without Docker:

```bash
conda env create -f environment.yml
conda activate S6E4_fast_lightgbm
python train_lightgbm.py
```

## Model Configuration

The training script supports:
- **Optuna trials**: Hyperparameter search for specified iterations
- **Weighted loss**: Handled through class weights for imbalance
- **Pruning**: Early stopping with Optuna's MedianPruner

Results are saved to:
- `results/best_hyperparameters.json` - Best hyperparameters
- `results/lightgbm_tuned.csv` - Predictions
- `results/trial_metrics.json` - All trial metrics`

## Requirements

- Docker >= 20.10
- Docker Compose >= 1.29 (for compose option)
- Or: Conda/Python 3.10+ with dependencies in `environment.yml`
