# Model comparison (5-fold stratified CV, 243,787 rows)

| Model                                                    | CV ROC-AUC      | Train time (5 folds)   |
|:---------------------------------------------------------|:----------------|:-----------------------|
| Logistic Regression, all 19 features (original baseline) | 0.7501 ± 0.0012 | 3s                     |
| Logistic Regression, 15 selected features (final)        | 0.7501 ± 0.0012 | 3s                     |
| Random Forest, 300 trees                                 | 0.7437 ± 0.0010 | 186s                   |
| LightGBM, regularised                                    | 0.7480 ± 0.0011 | 26s                    |
