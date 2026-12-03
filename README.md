# NYC Taxi Fare Prediction: Linear Regression vs. Multilayer Perceptron

Can a neural network price a New York taxi ride better than a linear model? This project predicts the fare of a trip from what is known at booking (pickup and dropoff coordinates, pickup time, and passenger count) and compares a simple baseline, linear regression, with an advanced method, a multilayer perceptron (MLP). Both models use the same cleaned data, engineered features, splits, and post-processing, and every modeling choice is made on a validation set before each test set is scored once.

Course project for IE 5640 *Data Mining for Engineering Applications*, Northeastern University, Fall 2026.

## Results

Test RMSE in dollars. The random split (70/15/15) tests trips like the training trips; the temporal split trains on 2009 to June 2013, validates on July to December 2013, and tests on 2014 to June 2015.

| Model | Random split | Temporal split |
|---|---|---|
| Linear regression, proposal features | 3.69 | 4.44 |
| Linear regression, engineered features (selected baseline) | 3.04 | 3.39 |
| MLP, engineered features, one tuned network (mean of 3 seeds) | 2.93 | 3.23 |
| MLP, engineered features, average of 10 networks | **2.88** | **3.16** |

- **Feature engineering does most of the work.** Street-grid geometry, Manhattan and airport zones, learned neighborhoods with route effects, the September 2012 fare change, and distance interactions account for 80% (random) and 82% (temporal) of the total improvement over the proposal's linear model.
- **The MLP still wins on both tests**, by \$0.16 and \$0.23 per trip, with lower error in every trip type, because it learns how location, distance, and time combine rather than adding separate effects.
- **Tuning the MLP's size gives no test gain** (a flat plateau of configurations), and most changes to training (scaling, activation, learning rate, batch size, Adam vs. L-BFGS) are within seed noise. **Averaging networks from different random starts** is the one change that helps on both test sets; bootstrap bagging is slightly worse.
- **Known rule changes must be inputs.** With only a continuous year, the MLP turns the 2012 fare step into a ramp and over-predicts 2014–2015 fares by \$1.10; given the fare-change date, its bias is −\$0.06.

### External check: Kaggle's test set

The same random-split models were scored as late submissions to the Kaggle competition [2], which evaluates RMSE on 9,914 test trips. `kaggle_submission.py` refits them, checks that each reproduces its test RMSE on our random split, and writes the submission files. Kaggle's test trips are not cleaned: 130 of them have a straight-line distance under 0.1 km or an endpoint outside NYC and are priced by fallback rules (see the script's docstring).

| Model | Our random-split test | Kaggle test |
|---|---|---|
| Linear regression, proposal features | 3.69 | 4.01 |
| Linear regression, engineered features | 3.04 | 3.42 |
| MLP, average of 10 networks (Phase 3 tuned settings) | 2.89 | **3.23** |

Every model scores about \$0.33 higher on Kaggle, but the ranking and the gaps hold: the MLP is \$0.18 better than the engineered linear model, and features give 76% of the total gain. In squared terms, Kaggle adds about the same error to every model (2.1–2.4 \$²). That pattern is consistent with an error source no model can fix, such as uncleaned fares and the trips priced by fallback rules.

## Data

`archive.zip` contains `uber.csv`: 200,000 New York trips from January 2009 to June 2015, with a row index, a trip key, the fare (target), the pickup time, pickup and dropoff coordinates, and the passenger count. It is the Kaggle *Uber Fares Dataset* [1], released under CC0: Public Domain. Its trips and fare structure match the Kaggle *New York City Taxi Fare Prediction* competition data [2]. The code reads the zip directly, so there is nothing to extract. Cleaning keeps 191,474 trips (95.7%).

## Layout

| Path | Contents |
|---|---|
| `phase2_analysis.ipynb` | Data audit, cleaning, exploratory analysis, feature engineering, pipeline, linear baseline, tariff post-processing, preliminary MLP, test evaluation on both splits |
| `phase3_tuning.ipynb` | Ridge penalty on the zone effects of the linear baseline; MLP random search with validation early stopping and 5-seed reruns; test evaluation of all models |
| `phase3_mlp.ipynb` | Staged MLP study starting from the tuned MLP: input scaling, target (fare vs. deviation from a tariff formula), activation, learning rate × batch size, Adam vs. L-BFGS, seed ensembles and bootstrap bagging; a change is adopted only if validation RMSE improves by more than \$0.01; test evaluation |
| `taxi/config.py` | Paths, seed, NYC geography (bounding box, airports, Manhattan polygon, street-grid angle), tariff constants, plot palette |
| `taxi/data.py` | Loading (reads `archive.zip` directly), data-quality flags, sequential cleaning, tariff lower bound |
| `taxi/geo.py` | Haversine and bearing, street-grid rotation, grid L1 distance, point-in-polygon |
| `taxi/features.py` | Deterministic features; feature sets and the ablation ladder; `SpatialZones` (KMeans) and the cross-fitted origin–destination encoders `ODResidualEncoder` (default) and `ODRateEncoder` |
| `taxi/splits.py` | Random 70/15/15 and temporal splits |
| `taxi/models.py` | scikit-learn pipelines (zones → scaling/encoding → linear regression, ridge-penalized zones, or MLP), input scalers, `ZoneRidge`, validation grids over zone settings, HC3 coefficient table |
| `taxi/tuning.py` | MLP trained step by step (Adam epochs or L-BFGS iteration blocks) with early stopping on the validation set; target maps, learning-rate decay, bootstrap rows; random search and staged variants |
| `taxi/postprocess.py` | Tariff rules applied to predictions (metered-minimum floor, JFK–Manhattan flat fare); `TariffBaseline`, the fare formula used as an MLP target offset |
| `taxi/evaluate.py` | RMSE, MAE, R², bias, segment tables, paired bootstrap for RMSE differences |
| `taxi/plots.py` | Figures |
| `report_figures.py` | Summary figures (`figures/fig_*.png`) and tables (`results/report_*.csv`); refits the five Phase 2 models and checks their test RMSE against the notebook's tables |
| `kaggle_submission.py` | Late submissions to the Kaggle competition: refits three random-split models, checks their test RMSE, prices the competition's test trips (with fallback rules for trips the cleaning would drop), and writes `kaggle/submission_*.csv` |
| `experiments/` | Side analyses: `od_encoder_validation.py` (origin–destination encoder comparison, validation only) and `tuned_ensemble_check.py` (ten-network ensemble of the tuned MLP), with their CSV outputs |
| `taxi_linreg_vs_mlp.py` | Original preliminary script, kept for reference |
| `figures/`, `results/` | Figures (PNG) and tables (CSV) written by the notebooks and scripts |

## Reproducing the results

Python 3.12 with the pinned versions in `requirements.txt`:

```bash
conda create -n ie5640 -c conda-forge python=3.12 --file requirements.txt
```

```bash
conda activate ie5640 && python -m ipykernel install --user --name ie5640 --display-name "Python (ie5640)"
```

Run the notebooks and scripts in this order from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ie5640 --ExecutePreprocessor.timeout=3600 phase2_analysis.ipynb
```

```bash
python report_figures.py
```

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ie5640 --ExecutePreprocessor.timeout=-1 phase3_tuning.ipynb
```

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ie5640 --ExecutePreprocessor.timeout=-1 phase3_mlp.ipynb
```

Each notebook rewrites its files in `figures/` and `results/`, and all randomness is seeded (`SEED = 42`). The Phase 2 notebook takes about 9 minutes; `report_figures.py` and the later notebooks read its zone settings from `results/ols_zone_grid.csv`. `phase3_tuning.ipynb` takes about 25 minutes (4 parallel fits). `phase3_mlp.ipynb` took about 7.5 hours on a 16 GB laptop, dominated by L-BFGS and the small learning rates; setting `SMOKE_DIR` to a folder runs it as a quick code check. The notebooks are committed with their outputs, so the results can be read without running anything.

To rebuild the Kaggle submissions, download `test.csv` and `sample_submission.csv` from the competition page [2] into `kaggle/` (competition data, not included here), then run the script below (about 5 minutes, after the notebooks):

```bash
python kaggle_submission.py
```

## References

1. M. Yasser H. (yasserh), *Uber Fares Dataset*, Kaggle, 2022. License: CC0: Public Domain. https://www.kaggle.com/datasets/yasserh/uber-fares-dataset
2. Kaggle and Google Cloud, *New York City Taxi Fare Prediction* (competition data). https://www.kaggle.com/c/new-york-city-taxi-fare-prediction
3. F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and É. Duchesnay, "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, 12:2825–2830, 2011.

```bibtex
@misc{yasserh2022uber,
  author       = {{M. Yasser H.}},
  title        = {Uber Fares Dataset},
  year         = {2022},
  howpublished = {Kaggle},
  url          = {https://www.kaggle.com/datasets/yasserh/uber-fares-dataset}
}

@article{pedregosa2011scikit,
  author  = {Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V. and Thirion, B. and Grisel, O.
             and Blondel, M. and Prettenhofer, P. and Weiss, R. and Dubourg, V. and Vanderplas, J. and Passos, A.
             and Cournapeau, D. and Brucher, M. and Perrot, M. and Duchesnay, E.},
  title   = {Scikit-learn: Machine Learning in {P}ython},
  journal = {Journal of Machine Learning Research},
  volume  = {12},
  pages   = {2825--2830},
  year    = {2011}
}
```

Generative AI (Claude) assisted with code and documentation; all results were produced by the code in this repository.
