# Predicting Hourly Casual Bike-Share Demand in Washington, D.C.

DS 4021 Final Project | Instructor: Javier Rasero | TAs: Kayla Kim and Yiqing Yang
Group: Luke Hakso, Thomas Gao, Shreyans Jain

## Repository Contents

This repository holds everything for our final project. We predict the number of
casual bike-share rides in a single hour in Washington, D.C. from five weather and
seven calendar variables, compare five tuned models with nested cross-validation,
and test the best one once on a held-out reporting set.

| Item | What it is |
|---|---|
| `README.md` | This file |
| `final_report.pdf` | Two-page final report with the research question, methods, results and discussion |
| `data/` | Original UCI data, the training (analysis) set, the held-out reporting set and the script that made the split |
| `notebooks/` | Descriptive analysis, the three individual modeling notebooks and the final reporting-set evaluation |
| `notebooks/results/` | Every saved output, meaning each member's CV results, search leaderboards, final scores and all figures |
| `OUTPUT/` | Output folder required by the rubric. It points to `notebooks/results/`, where the notebooks save their figures and tables, and every output also appears inline in the notebooks |

Notebooks should be run in this order: `descriptive_analysis.ipynb`, the three
individual notebooks in any order, then `final_evaluation.ipynb`, which reads the
individual results files.

## Section 1. Software and Platform

- **Python** 3.13 (Shreyans's notebook was run on Python 3.14)
- **Jupyter** notebooks (`.ipynb`), run in Jupyter Notebook / JupyterLab or VS Code
- **Packages**
  - pandas 3.0.5
  - numpy 2.5.3
  - scikit-learn 1.9.1 (1.6 or newer is required for shuffled `GroupKFold`)
  - matplotlib 3.11.2
  - seaborn
  - PyTorch (`torch`) 2.11.0, used in `neural_network_luke.ipynb` and `final_evaluation.ipynb`
- **Operating system** developed on macOS. The notebooks are plain Python and also run on Linux and Windows.

Install with

```bash
pip install pandas numpy scikit-learn matplotlib seaborn torch jupyter
```

Run every notebook from the `notebooks/` folder so the relative paths
(`../data/...` and `results/`) resolve.

## Section 2. Map of the Documentation

```
Machine-Learning-Final-Project/
├── README.md
├── final_report.pdf
├── .gitignore
├── OUTPUT/
│   └── README.md                          Points to notebooks/results/
├── data/
│   ├── make_reporting_set.py              Rebuilds the train / reporting split from original_data/
│   ├── SHA256SUMS.txt                     Checksums for the split files
│   ├── original_data/                     Unmodified UCI source
│   │   ├── Readme.txt
│   │   ├── day.csv
│   │   └── hour.csv
│   ├── analysis_set/                      TRAINING SET, 13,958 hours from 587 days
│   │   └── analysis_set_hour.csv
│   └── reporting_set_holdout/             REPORTING SET, 3,421 hours from 144 days
│       ├── reporting_set_hour.csv
│       └── reporting_set_dates.txt
└── notebooks/
    ├── descriptive_analysis.ipynb                         Group, exploratory plots and summary statistics
    ├── Thomas_Gao_PenalizedLinear_SVM.ipynb               Student 1, penalized linear regression and SVR
    ├── Shreyans_Jain_RandomForest_GradientBoosting.ipynb  Student 2, random forest and gradient boosting
    ├── neural_network_luke.ipynb                          Student 3, PyTorch neural network
    ├── final_evaluation.ipynb                             Group, model selection and reporting-set evaluation
    └── results/
        ├── thomas_gao_linear_svm_results.csv              Nested CV results, one row per model
        ├── shreyans_jain_ensembles_results.csv
        ├── luke_hakso_nn_results.csv
        ├── final_evaluation_scores.csv                    Reporting-set scores of the selected model
        ├── linear_grid_leaderboard.csv                    Full hyperparameter search tables
        ├── svr_grid_leaderboard.csv
        ├── rf_grid_leaderboard.csv
        ├── gb_grid_leaderboard.csv
        ├── nn_grid_leaderboard.csv
        ├── tg_best_configs.json                           Selected settings, Thomas
        ├── nn_best_config.json                            Selected settings, Luke (used by final_evaluation)
        ├── permutation_importance.csv                     Shreyans's permutation importance
        └── figures/
            ├── 01_target_distribution.png ... 12_pdp_hour_workingday.png   Shreyans (12 figures)
            ├── tg_01_target_and_hour_profile.png ... tg_09_permutation_importance.png   Thomas (9 figures)
            ├── nn_01_candidate_rmse.png ... nn_05_oof_predictions.png   Luke (5 figures)
            └── final_01_reporting_set.png                 Final evaluation
```

## Section 3. Group Member Responsibilities

| Group member | Individual modeling task | Notebook | Shared work |
|---|---|---|---|
| Thomas Gao | Student 1. Penalized linear regression (Ridge, Lasso and ElasticNet searched together) and support vector regression with an RBF kernel | `Thomas_Gao_PenalizedLinear_SVM.ipynb` | Split script fixes, README, final report |
| Shreyans Jain | Student 2. Random forest (bagging) and histogram gradient boosting (boosting) | `Shreyans_Jain_RandomForest_GradientBoosting.ipynb` | Data cleaning and repository setup |
| Luke Hakso | Student 3. Neural network built and trained in PyTorch | `neural_network_luke.ipynb` | Descriptive analysis and final evaluation notebooks |

All three trained only on the analysis set, with the same folds, seed and metrics.

## Research Question

How accurately can we predict the number of casual rides in a single hour in
Washington, D.C. from five weather and seven calendar variables, and which model
does it best?

## Data

UCI Bike Sharing dataset (Fanaee-T, 2013), Washington, D.C., 1 Jan 2011 to
31 Dec 2012, no missing values. We model the hourly table.

- **Target** `casual`
- **Calendar (7)** `season`, `yr`, `mnth`, `hr`, `weekday`, `holiday`, `workingday`
- **Weather (5)** `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
- **Identifier** `dteday`, used as the split and CV grouping key, not as a predictor

Dropped at split time are `registered` and `cnt` (both leak the target) and
`instant` (row index). They are still available in `data/original_data/`.

## Split

20% held out by whole calendar day, drawn at random within each month, seed 4021.
Splitting by day rather than by row keeps hours of the same day from landing on
both sides. Verified to have zero date overlap.

```bash
python3 data/make_reporting_set.py      # regenerate from original_data/
cd data && sha256sum -c SHA256SUMS.txt  # verify the files are byte-identical
```

The reporting set is loaded only in `final_evaluation.ipynb`. The individual
notebooks have a loader that refuses to open it.

## Shared Protocol

- Nested cross-validation, 5 outer and 3 inner `GroupKFold` splits, `groups = dteday`
- Seed 4021 everywhere
- Metrics R squared, RMSE and MAE in rides per hour. RMSE is the agreed selection metric
- All preprocessing inside `Pipeline` / `ColumnTransformer`, fit on training folds only

## Results

| Model | Nested CV RMSE | MAE | R² |
|---|---|---|---|
| Neural network (Luke) | 18.00 | 10.41 | 0.866 |
| Support vector regression (Thomas) | 18.03 | 9.65 | 0.866 |
| Gradient boosting (Shreyans) | 18.13 | 10.33 | 0.864 |
| Random forest (Shreyans) | 19.24 | 10.70 | 0.847 |
| Penalized linear regression (Thomas) | 19.74 | 10.37 | 0.840 |

Selected model is the neural network. On the reporting set it scored
**RMSE 17.52, MAE 9.97, R² 0.870**.

## References

1. H. Fanaee-T, "Bike Sharing," UCI Machine Learning Repository, 2013. [Online].
   Available: https://doi.org/10.24432/C5W894
2. H. Fanaee-T and J. Gama, "Event labeling combining ensemble detectors and
   background knowledge," *Prog. Artif. Intell.*, vol. 2, pp. 113-127, 2014.
3. E. Fishman, "Bikeshare: A review of recent literature," *Transport Rev.*,
   vol. 36, no. 1, pp. 92-113, 2016.
4. K. Gebhart and R. B. Noland, "The impact of weather conditions on bikeshare
   trips in Washington, DC," *Transportation*, vol. 41, no. 6, pp. 1205-1225, 2014.
5. D. Buck, R. Buehler, P. Happ, B. Rawls, P. Chung, and N. Borecki, "Are
   bikeshare users different from regular cyclists? A first look at short-term
   users, annual members, and area cyclists in the Washington, D.C., region,"
   *Transp. Res. Rec.*, no. 2387, pp. 112-119, 2013.
