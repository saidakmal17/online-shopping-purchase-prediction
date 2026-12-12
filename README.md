# Online Shopping Purchase Prediction

An end-to-end machine learning project examining whether historical browsing-session information can predict online purchases. A collaborative data science project presented here as a portfolio case study (December 2026).

## Project highlights

- Analyzed **12,330** shopping sessions with a 15.47% purchase rate.
- Compared a majority-class baseline, Logistic Regression and Random Forest.
- Improved test recall from **6.5% to 53.7%** and F1-score from **0.115 to 0.402**.
- Built an interactive notebook-based prediction demo using a saved model and a 0.41 threshold.

## Dataset and methodology

The UCI Online Shoppers Purchasing Intention Dataset includes 17 original predictors and a binary target, `Revenue`. We retained identical rows because distinct sessions may share recorded characteristics, and excluded `PageValues` as a precaution against outcome-related leakage, leaving 16 predictors.

The workflow uses an 80/20 stratified train/test split (9,864 / 2,466), training-only preprocessing pipelines, five-fold stratified cross-validation, model selection by mean Average Precision, threshold selection by F1-score, balanced class weighting, and an eight-combination Grid Search. The selected Random Forest uses 150 trees, no explicit maximum depth, minimum leaf size 3, balanced class weights, and a classification threshold of 0.41.

## Results

| Metric | Original RF | Threshold-only RF | Optimized RF |
|---|---:|---:|---:|
| Accuracy | 84.4% | 69.3% | 75.3% |
| Precision | 47.2% | 28.8% | 32.1% |
| Recall | 6.5% | 66.8% | 53.7% |
| F1-score | 0.115 | 0.403 | 0.402 |
| Average Precision | 0.347 | 0.347 | 0.364 |
| True positives | 25 | 255 | 205 |
| False positives | 28 | 629 | 433 |

The optimized configuration was retained based on training-data validation. It detects 180 additional purchasing sessions relative to the original model, with a trade-off in precision and accuracy. The threshold-only model has marginally higher test F1; the weighted model has higher test Average Precision. These are follow-up evaluations on a previously examined test set, not independent external validation.

![Test performance comparison](outputs/figures/12_optimized_test_comparison.png)

![Confusion matrices](outputs/figures/13_optimized_confusion_matrices.png)

## Interactive demonstration

The notebook includes a 16-feature interactive predictor and two reproducible hypothetical sessions. Scores of 0.61% and 50.38% yield no purchase and purchase classifications respectively. These are uncalibrated scores, not verified real-world probabilities; the examples demonstrate functionality rather than accuracy.

![Example predictions](outputs/figures/14_application_demo.png)

## Repository contents

- [Implementation notebook](Online_Shopping_Purchase_Prediction.ipynb): all 19 stages, with recorded outputs.
- [Dataset and attribution](data/README.md).
- [Charts](outputs/figures/) and [evaluation outputs](outputs/), including CSV and JSON files.
- [Project presentation](presentation/Project_Presentation.pdf): supplementary project summary.
- [Dependencies](requirements.txt): direct library versions recorded in the notebook where available.

## Reproduce the project

**Google Colab:** Open the notebook in Colab, upload `data/online_shoppers_intention.csv` as `online_shoppers_intention.csv` into the runtime working directory, install dependencies if necessary, and run all cells in order. The notebook records software versions. Grid Search can take several minutes.

**Local Jupyter:** From the repository root, use an isolated Python environment (original recorded Python version: 3.13.18):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook Online_Shopping_Purchase_Prediction.ipynb
```

The notebook locates the CSV in `data/` or the working directory, uses random state 42, and generates models and results under `outputs/`. Trained binary model files are intentionally excluded from version control; rerun the notebook to regenerate them. Exact reproducibility depends on the runtime and library versions. The requirements list is based on recorded direct dependencies, not a fully tested lockfile.

## Limitations and responsible use

Historical, imbalanced, completed-session data; 29 test sessions share predictor profiles with training sessions. Full-data exploratory analysis, repeated validation-fold selection and test-set reuse limit the strength of generalization claims. Scores are uncalibrated; fairness and real-time performance have not been validated. This is an offline proof of concept, not a commercial targeting system. Associations are not causal evidence.

## Credits and attribution

Team: Saidakmal, Bexruz and Sarvar. AI assistance was used in documentation and presentation preparation.

Dataset: Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5F88Q). Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Technical resources: [Python](https://www.python.org/), [pandas](https://pandas.pydata.org/docs/), [NumPy](https://numpy.org/doc/), [scikit-learn](https://scikit-learn.org/stable/), [Matplotlib](https://matplotlib.org/stable/), [joblib](https://joblib.readthedocs.io/), [IPython](https://ipython.readthedocs.io/), [ipywidgets](https://ipywidgets.readthedocs.io/), [Google Colab](https://colab.research.google.com/).

No open-source license has been assigned to the team-created code or presentation pending team approval.
