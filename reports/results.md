# Results on the 10kGNAD test split

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority class | 0.1634 | 0.0312 |
| TF-IDF + logistic regression | 0.8862 | 0.8911 |

## TF-IDF + logistic regression: per class

| Section | Precision | Recall | F1 | Test articles |
|---|---|---|---|---|
| Etat | 0.945 | 0.776 | 0.852 | 67 |
| Inland | 0.865 | 0.882 | 0.874 | 102 |
| International | 0.878 | 0.854 | 0.866 | 151 |
| Kultur | 0.923 | 0.889 | 0.906 | 54 |
| Panorama | 0.817 | 0.851 | 0.834 | 168 |
| Sport | 0.992 | 0.975 | 0.983 | 120 |
| Web | 0.906 | 0.917 | 0.911 | 168 |
| Wirtschaft | 0.832 | 0.879 | 0.855 | 141 |
| Wissenschaft | 0.931 | 0.947 | 0.939 | 57 |

Not run, so not in the table: Fine-tuned transformer.
