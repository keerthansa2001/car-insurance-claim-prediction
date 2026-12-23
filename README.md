# Car Insurance Claim Prediction

A machine learning coursework project exploring binary classification of car insurance claims. This repository presents the complete 2025 collaborative project at Wright State University, comparing three classifiers on a severely imbalanced dataset.

## Problem and dataset

Predict the binary target `is_claim` from policy, vehicle, and policyholder characteristics. The supplied labeled dataset contains 58,592 observations, including 3,748 positive cases (6.40%). Severe class imbalance makes accuracy alone misleading.

Dataset source: [Car Insurance Claim Prediction](https://www.kaggle.com/datasets/ifteshanajnin/carinsuranceclaimprediction-classification/data). Raw data is not distributed in this repository.

## Methods

### Logistic regression

1. Drop the policy identifier, encode categorical columns, and inspect missing values and feature correlations.
2. Screen features using univariate ROC-AUC and a fixed feature exclusion list.
3. Create a stratified 80/20 training/validation split.
4. Standardize training features and apply SMOTE to the training partition.
5. Tune logistic regression using three-fold grid search with F1 scoring.
6. Explore a classification threshold and visualize the confusion matrix.

### K-nearest neighbors

1. Drop the policy identifier, encode categorical columns and inspect data quality and feature correlations.
2. Create a stratified 80/20 training/validation split, standardize features and apply SMOTE to the training partition.
3. Explore mutual information scores (the historical notebook plots these scores but does not use them to subset the model features).
4. Tune neighbor count and distance metric through three-fold grid search, using F1 scoring.
5. Explore the classification threshold and report evaluation metrics and confusion matrix.

### Neural network from scratch

- NumPy implementation with sigmoid activations, a 64-neuron hidden layer, feedforward computation and backpropagation.
- Weighted training to address class imbalance (positive-class weight: 15).
- 200 epochs, learning rate 0.001, and classification threshold 0.5.

## Original combined experiment results

| Metric | Logistic regression | K-nearest neighbors | Neural network |
|---|---:|---:|---:|
| Precision | 0.0769 | 0.0810 | 0.0846 |
| Recall | 0.7173 | 0.2400 | 0.6481 |
| F1 | 0.1389 | 0.1212 | 0.1496 |
| ROC-AUC | 0.5751 | 0.5387 | 0.5822* |
| Accuracy | 0.4308 | 0.7772 | 0.5247** |

*The neural network ROC-AUC was computed from hard classifications, not scores, and is not directly comparable to the probability-based values for the other models.

**Neural network validation accuracy is calculated from the recorded combined confusion matrix (6,149 / 11,719), rather than the training loss-based statistic labeled accuracy. The neural network also used a different validation split and random weight initialization. These are historical exploratory results, not a controlled head-to-head benchmark.

An always-negative classifier achieves approximately 93.6% accuracy on the full labeled dataset. The low precision of the experiments highlights the challenge of detecting rare claims.

The original logistic regression screening used labels before splitting; SMOTE was applied before cross-validation for LR/KNN, and threshold selection reused validation labels. See the [evaluation notes](docs/evaluation.md) for additional limitations and suggested improvements.

## Final combined implementation

Start with [combined_models.ipynb](notebooks/combined_models.ipynb), which includes all three models, test-set inference, probability distribution comparison and a correlation heatmap. The three individual notebooks are the final standalone experiments, included for reference. The combined notebook preserves the historical validation results while correcting test-time category encoding and ensuring KNN uses its own selected threshold. Updated test predictions and plots are not precomputed.

See [evaluation notes](docs/evaluation.md) for the original model results and remaining methodological limitations.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Download `train.csv` and `test.csv` from the dataset source and place them in `data/`. Open `notebooks/combined_models.ipynb` and run the cells in order. For standalone training experiments, open `notebooks/logistic_regression.ipynb`, `notebooks/knn.ipynb`, or `notebooks/neural_network.ipynb` instead. Generated prediction files are written to `results/` and excluded from version control. The original notebooks used Python 3.13.2; exact historical dependency versions were not provided.

## Contributors

| Contributor | Implementation |
|---|---|
| Keerthan Suresh | Logistic regression and K-nearest neighbors; combined model comparison |
| Isabella Livingston | Neural network from scratch |

The neural network is shared with Isabella's permission and retains her original attribution. The external reference notebook, raw datasets, intermediate experiments, and coursework reports are excluded.
