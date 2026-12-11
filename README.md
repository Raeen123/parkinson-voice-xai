# Parkinson’s Disease from Voice: Statistics and Explainable Machine Learning

A step-by-step notebook that asks two questions about sustained-vowel voice recordings:

1. Do dysphonia measures differ between people with Parkinson’s disease (PD) and healthy controls?
2. Can a model classify **people it has never seen**, and what does that model rely on?

> **Research and teaching only. This is not a diagnostic tool.**

## Dataset

[UCI Parkinsons (Oxford Parkinson’s Disease Detection)](https://archive.ics.uci.edu/dataset/174/parkinsons): 195 voice recordings with 22 acoustic features. Each person contributed several recordings. The notebook downloads the data automatically.

## Method

The **subject**, not the recording, is the unit of analysis. Splitting recordings at random puts the same voice in both training and test sets and inflates performance.

| Stage | What is done |
|---|---|
| Data quality | Missing values, duplicates, label consistency, class balance |
| Exploration | Distributions, Spearman correlation, redundancy, PCA |
| Statistics | Shapiro–Wilk, Levene, Mann–Whitney U, Cliff’s delta with bootstrap CI, Benjamini–Hochberg FDR |
| Pitfall demos | Pseudoreplication and data leakage |
| Models | Logistic Regression, SVM (RBF), Random Forest, Gradient Boosting |
| Validation | Nested, repeated, subject-grouped cross-validation; label permutation test |
| Metrics | AUC, balanced accuracy, sensitivity, specificity, Brier score, calibration |
| Interpretability | Coefficient stability, grouped permutation importance, exact Shapley values per feature family |
| Sensitivity analysis | Performance without pitch features |

## Quick Start

```bash
pip install numpy pandas "scipy>=1.11" matplotlib seaborn scikit-learn jupyter
jupyter notebook parkinson_voice_stepwise.ipynb
```

You can also upload the notebook to Google Colab and choose **Run all**. Without internet access, place `parkinsons.data` next to the notebook.

## Results

Data used: 195 recordings from 32 subject IDs (24 PD, 8 healthy). The UCI description reports 31 people (23 PD); the analysis follows the IDs in the file.

### Group differences

17 of 22 features differ between groups after FDR correction (q < 0.05, subject-level medians). HNR, DFA and the three pitch measures do not.

| Feature | Cliff’s delta [95% CI] | q (FDR) |
|---|---|---|
| PPE | 0.85 [0.63–1.00] | 0.001 |
| spread1 | 0.85 [0.63–1.00] | 0.001 |
| spread2 | 0.72 [0.34–0.98] | 0.012 |
| MDVP:APQ | 0.70 [0.42–0.92] | 0.013 |

![Effect sizes](figures/effect_sizes.png)

### Why the unit of analysis matters

- Testing recordings as independent samples gives p ≈ 1.6 × 10⁻¹⁶ for PPE; testing subjects gives p ≈ 8.8 × 10⁻⁵.
- Random Forest AUC is 0.96 with a random split of recordings and 0.80 when split by subject (single 4-fold run).

### Classification of unseen subjects (nested, repeated, grouped CV)

| Model | AUC [95% CI] | Balanced accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| Logistic Regression | 0.83 [0.65–0.97] | 0.65 | 0.79 | 0.50 |
| SVM (RBF) | 0.75 [0.53–0.93] | 0.67 | 0.96 | 0.38 |
| Random Forest | 0.73 [0.50–0.91] | 0.69 | 1.00 | 0.38 |
| Gradient Boosting | 0.75 [0.52–0.94] | 0.69 | 1.00 | 0.38 |

A permutation test with a fixed Logistic Regression (C = 0.1) gives AUC 0.78, p = 0.026.

![ROC and calibration](figures/roc_calibration.png)

**Reading these numbers:** the signal is above chance, but specificity is low and the confidence intervals are wide. These models are not usable for screening.

### Interpretability

The nonlinear family (RPDE, DFA, spread1, spread2, D2, PPE) has the largest permutation importance and mean absolute Shapley value.

![Shapley values by feature family](figures/shapley_families.png)

The explanations (Section 7) and the pitch sensitivity analysis (Section 8) use Logistic Regression with default regularisation (C = 1), not the tuned models above. With C = 1, repeated grouped CV gives AUC 0.70 with all features and 0.76 without pitch features.

## Limitations

- Small sample with very few healthy controls, so confidence intervals are wide.
- The file has no age, sex, medication state or disease stage, so confounding cannot be controlled.
- No external validation.
- The best model is chosen after comparing four, so its score is somewhat optimistic.
- Explanations describe the model, not the biology of the disease.

## Citation

Little, M. (2007). *Parkinsons* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74 (CC BY 4.0)

Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A. E., & Moroz, I. M. (2007). Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection. *BioMedical Engineering OnLine*, 6, 23. https://doi.org/10.1186/1475-925X-6-23

## Author

**Raeen Ahani Azari** · [GitHub](https://github.com/Raeen123) · [LinkedIn](https://www.linkedin.com/in/raeen-ahani-azari-255b87166/) · [ORCID](https://orcid.org/0009-0009-1476-630X)
