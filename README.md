# Tropical cyclone ET dataset

Predict extratropical transition (ET) in the western North Pacific (WP), eastern
North Pacific (EP), and North Atlantic (NA) using IBTrACS v04r01 and ERA5.

## Dataset construction

- **Identify storms with recorded ET and usable histories.**
  - The storm reaches tropical depression strength or higher in IBTrACS
    main-track USA reports.
  - At least 96 hours elapse from the first tropical report to ET. Positions
    are available at every required 6-hour time in the pre-ET history, and the
    storm is at least a tropical depression at all eight forecast times in the
    final 48 hours before ET.
- **Assign labels.**
  - **Class 0.** USA reports verify an ET-free 48-hour forecast horizon.
  - **Class 1.** ET occurs within 24 hours after the forecast time.
  - **Class 2.** ET occurs more than 24 hours and up to 48 hours after the forecast time.
  - Each eligible ET storm contributes four Class 1 and four Class 2 samples.
- **Split and balance.**
  - Split by season and keep each storm in one split. Train on 1980–2015,
    validate on 2016–2020, and test on 2021–2025.
  - Keep all eligible validation and test samples and all Class 1 and Class 2
    training samples from storms with confirmed ET.
  - `train_samples.csv` samples training Class 0 candidates to match the Class 1
    count. It aims to draw half from forecast times more than 48 hours before
    confirmed ET and half from storms with no recorded ET.
  - `train_all_samples.csv` keeps every training candidate, for class-weighted training.

## Features

Every feature is computed at each 6-hour history time from 48 hours before the
forecast time through the forecast time.

| Feature | Source | Description |
| --- | --- | --- |
| `latitude` | IBTrACS | USA latitude |
| `heading_sin`, `heading_cos` | IBTrACS | Direction of motion over the previous 6 h, clockwise from north |
| `translation_speed` | IBTrACS | Great-circle speed over the previous 6 h (m/s) |
| `central_pressure` | IBTrACS | USA central pressure (hPa) |
| `vertical_shear` | ERA5 | 200–850 hPa shear of the mean wind within 500 km (m/s) |
| `sst` | ERA5 | Mean ocean SST within 500 km (°C) |
| `cps_b` | ERA5 | Cyclone phase space thermal asymmetry B, 900–600 hPa thickness right minus left of motion within 500 km (m) |
| `cps_minus_vtu` | ERA5 | Cyclone phase space −V_T^U, slope of the 500 km height range against ln p from 600 to 300 hPa (m; positive = warm core) |

Motion uses the next 6 hours where no earlier USA position exists. The summary
file also gives each feature at the forecast time and, except heading, its
24-hour and 48-hour changes.

## Scripts

Run them in this order from the project root.

### `01_ibtracs_stats.py`

- Reads `data/raw/Ibtracks/ibtracs.ALL.list.v04r01.csv` and builds a storm catalog.
- Summarizes cyclone counts, ET counts and percentages, and usable ET tracks by basin.
- Writes `data/processed/ibtracs_stats.csv`.

### `02_build_dataset.py`

- Reuses the storm catalog and track filters from `01_ibtracs_stats.py`.
- Records each sample's ID, storm ID, label, forecast time, and history bounds.
- Writes `train_samples.csv`, `train_all_samples.csv`, `val_samples.csv`, and
  `test_samples.csv` under `data/processed/`.

### `03_extract_features.py`

- Run on Casper with access to the GDEX ERA5 archive (d633000). It reads SST,
  200 and 850 hPa winds, and geopotential at 900 and 600–300 hPa.
- Writes `data/processed/features/{split}_features.csv` with one row per sample
  and history time, and `{split}_summary.csv` with one row per sample.

### `04_ML.ipynb` and `models.py`

- `models.py` holds the logistic regression, random forest, and MLP models, the
  two-step classifier, prior correction, the experiment runners, the storm-level
  bootstrap, and the plots.
- `04_ML.ipynb` runs three tests, each using the best result of the one before:
  data structure, training data, and feature exclusion. Each case gets its own
  hyperparameter search, and each choice is checked with a storm-level paired
  bootstrap on the validation set.
- Saves result tables and the chosen options (`selected_options.json`) to
  `data/processed/ml_results/`. `run_04_ML.sh` runs it as a Casper batch job.

### `05_ML_results.ipynb`

- Trains and evaluates the three models with True/False options set at the top
  (structure, training data, feature forms, variables, models, tuning), or with
  the options saved by `04_ML.ipynb`.
- Reports test metrics with storm-level bootstrap intervals, per-class scores,
  confusion matrices, precision-recall curves, and random forest importance.

## Sample distribution

| Split | Class 0 | Class 1 | Class 2 | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 972 | 972 | 972 | 2,916 |
| Validation | 2,697 | 256 | 256 | 3,209 |
| Test | 1,946 | 172 | 172 | 2,290 |
| **Total** | **5,615** | **1,400** | **1,400** | **8,415** |

`02_build_dataset.py` prints the class counts of `train_all_samples.csv`.
