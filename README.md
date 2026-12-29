# SPARK -- Switchback Prediction with an Automated Regression Kit

A physics-informed logistic regression classifier for identifying magnetic
switchbacks in Parker Solar Probe (PSP) magnetic field and plasma
measurements. "Prediction" here means the probability that the model assigns
to each time window of observed data; it does not refer to forecasting.

Training labels are drawn directly from the highest-confidence events in the
[Huang et al. (2023)](https://sprg.ssl.berkeley.edu/data/psp/data/sci/sweap/lists/Switchbacks_PSP/)
switchback catalog rather than from a rule defined on the model's own input
features, avoiding the circularity of self-referential labeling. The
independent [Pecora et al. (2022)](http://astroplasmas.unical.it/SBDB/)
catalog is withheld from training entirely and used only as an out-of-sample
evaluation benchmark (available through PSP Encounter 8).

## Applying SPARK to new data

The trained model used in the paper is in `spark_lr/spark_model_v1.joblib`,
so no training or catalog is needed. Python 3.11 or newer is required.

```bash
git clone https://github.com/ashokcoding/SPARK.git
cd SPARK
pip install -r requirements.txt
python apply_spark.py --date 2022-06-05
```

The last command downloads the FIELDS magnetic field and SPAN-I proton moments
for one PSP day with `pyspedas`, then applies the model. To use your own data,
give a CSV or tab-separated file instead:

```bash
python apply_spark.py --file my_data.csv
```

The file needs these columns:

| Column | Content |
|---|---|
| `Datetime` | time at the cadence of the plasma instrument |
| `B_r`, `B_t`, `B_n` | magnetic field in RTN (nT), matched to those times |
| `V_r`, `V_t`, `V_n` | proton velocity in RTN (km/s) |
| `ProtonDensity` | proton number density (cm^-3) |

Use one continuous interval, preferably a full day, because the background
field is a 3 h running mean.

**Output.** `spark_windows.csv` gives a probability for every 20 s window
(10 s step). `valid` is `False` where 20% or more of the `V_t` samples in a
window repeat the previous value, which indicates gap filling.
`spark_events.csv` merges consecutive flagged windows into events.

**Threshold.** The threshold tuned on the training data (0.785) does not
transfer to other encounters, so choose one for your interval with `--tau`,
for example by comparing with a catalog or by inspecting the time series.
Without `--tau`, the script flags the 5% of windows with the highest
probability (change with `--top`). That fraction is a convenience setting, not
a calibrated detection rate.

**Saturation.** On some late encounters most windows have probabilities close to
1. On 2023-06-21 (Encounter 16), 89% of valid windows are at or above 0.99. A
threshold then separates events poorly, and the script prints a warning when
more than a quarter of the windows reach 0.99.

**Scope.** The model was trained on PSP SPC data from Encounters 1, 2, 4, and
5. The paper describes its limitations on SPAN-I data and in later encounters.
It has not been tested on other spacecraft.

## What's in this repo

This is the **pipeline code and the analysis scripts** -- not a turnkey
reproducible bundle. Not included, either for size or licensing reasons:
- Raw PSP FIELDS/SWEAP data (available from
  [CDAWeb](https://cdaweb.gsfc.nasa.gov/))
- The Huang et al. and Pecora et al. catalog files themselves (see links
  above)
- Any pre-merged MAG+SPC data bundles or the Pecora `SignalROI` catalog
  files used during development -- point the loading/plotting scripts at
  your own copies of the raw CDAWeb and catalog data instead. Scripts look
  for them under `data/` (override with the `SPARK_DATA_DIR` environment
  variable).

### `spark_lr/` -- pipeline modules

| Module | Role |
|---|---|
| `../apply_spark.py` | Command-line script that applies the trained model to a PSP day or to your own table |
| `catalogs.py` | Parses the Huang et al. (training labels) and Pecora et al. (evaluation only) catalogs into a common interval representation; labels arbitrary time windows by catalog overlap |
| `data_quality.py` | Detects forward-filled (instrument-artifact) stretches in SPC velocity data and flags windows to exclude |
| `features.py` | Windowing (20 s window / 10 s hop by default) and the 9 physics-based features (rotation fraction, velocity--magnetic-field correlation `corr_vb`, Alfven speed, etc.), including a rolling-background-field fix for the rotation metric |
| `model.py` | Trains the logistic regression classifier once on pooled training data, with grouped cross-validation and out-of-fold threshold tuning |
| `evaluate.py` | Applies a frozen model to new data (inference only, no retraining) and merges positive windows into discrete events |
| `load_later_encounters.py` | Loads MAG + SPAN-I data for encounters beyond the training set directly via `pyspedas`/`cdflib` |
| `plot_comparison.py`, `plot_comparison_2panel.py`, `plot_prc_e6.py` | Figure-generation scripts (3-panel Huang/Pecora/SPARK comparison, 2-panel Huang/SPARK comparison, precision-recall curve) |
| `build_encounter_table.py`, `build_figure_notebook.py` | Batch-processing / notebook-generation scripts used to produce manuscript tables and figures |

### `spark_lr/` -- robustness and sensitivity analyses

| Script | Analysis |
|---|---|
| `robustness.py` | Shared helpers: encounter loading (SPC or native-cadence SPAN-I), window feature tables, catalog labels, scoring |
| `exp_window_and_size.py` | Window duration (10--120 s) and training-set size (leave-one-encounter-out) |
| `exp_spani_tables.py`, `exp_mixed_period.py` | SPAN-I feature tables and early / late / mixed-period training designs |
| `exp_ablate.py` | SPC versus SPAN-I comparison, feature ablations, the rotation-fraction baseline, catalog agreement and label quality |
| `exp_instrument_identical_windows.py` | SPC versus SPAN-I feature agreement on identical windows |
| `results/*.csv` | Output tables of the analyses above |

### Notebooks

- `Figure.ipynb` -- the comparison figures, with each encounter's plotting code
  written out individually (not behind a shared function) for easy restyling.
  The Huang et al. panel shows the spike interval used as the label.
- `Figure_robustness.ipynb` -- the window-duration and training-set-size
  figure, read from `spark_lr/results/`.

## A note on solver choice

`model.py` explicitly uses scikit-learn's `liblinear` solver rather than the
default `lbfgs`: in scikit-learn 1.9.0, `lbfgs` throws spurious numerical
warnings (divide-by-zero / overflow) when fitting this data, even though it
converges to coefficients identical to `liblinear` to within numerical
precision. `liblinear` converges without those warnings.

## Requirements

See `requirements.txt`. Data loading additionally requires network access
to CDAWeb via `pyspedas`.
