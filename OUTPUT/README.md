# OUTPUT

Every output from this project is shown inline in the notebooks, and the notebooks
also save copies to `notebooks/results/`. That folder holds

- `figures/` with every figure from the individual, descriptive and final evaluation notebooks
- each member's nested cross-validation results (`*_results.csv`)
- the full hyperparameter search tables (`*_grid_leaderboard.csv`)
- the selected model settings (`nn_best_config.json`, `tg_best_configs.json`)
- the reporting-set scores of the selected model (`final_evaluation_scores.csv`)

We kept the outputs next to the notebooks so their relative paths work, which is why
this folder only has this note.
