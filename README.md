# Predicting Hourly Casual Bike-Share Demand in Washington, D.C.

DS 4021 | Instructor: Javier Rasero
Group: Luke Hakso, Thomas Gao, Shreyans Jain

## Research Question

How accurately can we predict the number of casual rides in a single hour in
Washington, D.C. from five weather and seven calendar variables?

## Data

UCI Bike Sharing dataset (Fanaee-T, 2013), Washington D.C., 1 Jan 2011 to
31 Dec 2012, no missing values. We model the hourly table.

- **Target:** `casual`
- **Calendar (7):** `season`, `yr`, `mnth`, `hr`, `weekday`, `holiday`, `workingday`
- **Weather (5):** `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
- **Identifier:** `dteday` (split key, not a predictor)

Dropped at split time: `registered` and `cnt` (both leak the target), `instant`
(row index). Still available in `data/original_data/`.

## Structure

```
data/
├── original_data/           Unmodified UCI source (Readme.txt, day.csv, hour.csv)
├── analysis_set/            analysis_set_hour.csv   13,958 rows, 587 days
├── reporting_set_holdout/   reporting_set_hour.csv   3,421 rows, 144 days
│                            reporting_set_dates.txt
├── make_reporting_set.py
└── SHA256SUMS.txt
notebooks/                   One final notebook per member
├── Thomas_Gao_PenalizedLinear_SVM.ipynb
├── Shreyans_Jain_RandomForest_GradientBoosting.ipynb
├── neural_network_luke.ipynb
└── results/                 Each member's results CSV, search leaderboards, figures/
```

Each notebook runs from the `notebooks/` folder or the repo root and reads only
`data/analysis_set/analysis_set_hour.csv`.

## Split

20% held out by whole calendar day, drawn at random within each month, seed 4021.
Splitting by day rather than by row keeps hours of the same day from landing on
both sides. Verified: zero date overlap.

```bash
python3 data/make_reporting_set.py      # regenerate from original_data/
cd data && sha256sum -c SHA256SUMS.txt  # verify the files are byte-identical
```

The reporting set is untouched until final evaluation.

## Individual Assignments

| Student | Slot | Models | Notebook |
|---|---|---|---|
| Luke Hakso | 3 | Neural network (PyTorch) | `neural_network_luke.ipynb` |
| Thomas Gao | 1 | Penalized linear regression (Ridge/Lasso/ElasticNet) + support vector regression (RBF `SVR`) | `Thomas_Gao_PenalizedLinear_SVM.ipynb` |
| Shreyans Jain | 2 | Random Forest + Gradient Boosting | `Shreyans_Jain_RandomForest_GradientBoosting.ipynb` |

All train on the analysis set only.

## Shared Protocol

- `GroupKFold`, 5 folds, `groups = dteday`
- Seed 4021
- Metrics: R squared, RMSE, MAE
- Preprocessing inside `Pipeline` / `ColumnTransformer`

## Environment

`python>=3.10`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `torch` (Luke)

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
