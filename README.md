# WaferVision

**AI-Powered Semiconductor Wafer Defect Pattern Classification**

WaferVision is a machine learning application that classifies semiconductor wafer defect patterns using real wafer bin maps from the WM-811K dataset.

The project combines feature engineering, machine learning, model evaluation, automated testing, and an interactive Streamlit dashboard.

## Features

- Classifies 9 wafer defect pattern categories
- Uses a Random Forest classifier with 150 trees
- Extracts 65 spatial features from each wafer map
- Visualizes real wafer bin maps
- Displays predicted and actual defect labels
- Shows estimated class probabilities
- Includes automated feature extraction and model inference tests

## Dashboard Preview

![WaferVision AI Dashboard](docs/wafervision-dashboard.png)

## Model Performance

| Metric | Result |
|---|---|
| Model | Random Forest |
| Training Samples | 675 |
| Test Samples | 225 |
| Test Accuracy | 71.11% |
| Macro F1 | 0.6992 |
| Features | 65 |
| Classes | 9 |
| Overlapping Lots | 0 |

**Evaluation methodology:** A lot-aware train/test split using StratifiedGroupKFold was applied to a balanced 900-wafer development sample.

These are preliminary experimental results, not independently validated manufacturing performance. Feature selection was previously explored on the same development dataset.

## Defect Categories

Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, and none.

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Pytest
- Joblib

## Getting Started

Clone the repository and enter the project directory:

`git clone https://github.com/kyliekeem/wafervision.git`

`cd wafervision`

Create and activate a virtual environment:

`python3 -m venv .venv`

`source .venv/bin/activate`

Install dependencies:

`python -m pip install -r requirements.txt`

Launch the dashboard:

`python -m streamlit run app.py`

The committed demo maps and trained model allow the dashboard to run without downloading the original WM-811K dataset.

## Automated Testing

Run the test suite:

`python -m pytest -v`

The current suite contains five tests covering feature extraction and saved-model inference.

## Dataset

**WM-811K Wafer Map Dataset**

Source: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

Dataset license: CC0 — Public Domain.

The original dataset contains 811,457 wafer maps. A balanced subset of 900 labeled maps was used for the initial model development.

Large raw and processed datasets are excluded from this repository. Retraining requires preparing the feature dataset separately.

## Limitations

- Model performance has not been validated on a fully independent external dataset.
- The development sample is small and artificially class-balanced.
- Demo examples may overlap with training data and should not be used as evaluation results.
- Predicted class probabilities are not calibrated confidence scores.
- This is an educational prototype, not a production semiconductor inspection system.

## Project Status

**WaferVision v0.1 — Functional MVP**

Developed as an engineering portfolio project demonstrating applied machine learning, semiconductor data analysis, feature engineering, software development, and automated testing.