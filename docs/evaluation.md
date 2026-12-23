# Evaluation notes

## Original combined notebook (2025)

| Metric | Logistic regression | KNN | Neural network |
|---|---:|---:|---:|
| Accuracy | 0.430753 | 0.777199 | 0.5247 (approx.) |
| Precision | 0.076890 | 0.081045 | 0.0846 |
| Recall | 0.717333 | 0.240000 | 0.6481 |
| F1 | 0.138892 | 0.121171 | 0.1496 |
| ROC-AUC | 0.575116 | 0.538708 | 0.5822 (hard labels) |

The dataset has 58,592 labeled observations (3,748 positive) and 39,063 unlabeled test observations. The test data is unlabeled and no test accuracy is demonstrated.

The neural network used a different validation split, with a recorded confusion matrix of [[5659, 5304], [266, 490]]. Its validation accuracy is computed from that matrix, and its printed training accuracy is a loss-derived proxy. Its reported ROC-AUC and average precision used hard predictions, unlike the probability-based ROC-AUC of the other models. Its original standalone and combined runs differ because the weights were randomly initialized. Treat these results as exploratory rather than a controlled comparative benchmark.

## Repository changes

The final combined notebook uses portable data paths and writes predictions to results/. LR and KNN reuse categorical encoders fitted during training for test inference. KNN now selects its own threshold before predicting test labels. New test predictions and comparison plots must be regenerated; historical validation outputs have not been rerun. The original neural network implementation and attribution are retained, apart from file path adjustments.

## Methodological limitations

- Logistic regression feature screening used the entire labeled dataset before splitting.
- Logistic regression and KNN had SMOTE before cross-validation rather than within each training fold.
- The threshold was tuned and evaluated on the same validation partition.
- KNN mutual information scores were exploratory rather than used to subset features.
- The neural network encodes the combined train and test inputs before splitting and has no fixed random seed for weight initialization.
- Ordinal encodings may create artificial distances between categories.

A stronger follow-up would fit preprocessing, feature selection and resampling inside each cross-validation fold, align evaluation splits and metrics across models, and use a separate untouched labeled holdout. No production or independent test performance claim is made.
