# Steel Industry Electricity Demand Analysis

An end-to-end machine-learning project for analyzing electricity consumption in a steel plant. The pipeline prepares the supplied interval data, evaluates regression models for energy usage, and compares classifiers for identifying peak-load intervals.

## Project contents

| File | Description |
| --- | --- |
| `solution.py` | Complete analysis and modeling pipeline; can be run as a Python script. |
| `solution_new.ipynb` | Jupyter notebook version of the pipeline. |
| `Steel_industry_data.csv` | Input dataset; keep it alongside the script or notebook. |
| `requirements.txt` | Python package dependencies. |
| `README_OEL.txt` | Assignment-specific notes and interpretation guidance. |

## Requirements

- Python 3.9 or newer
- The packages listed in `requirements.txt`
- The supplied `Steel_industry_data.csv` file

Install the dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
```

## Run the analysis

### Python script

```bash
python solution.py
```

Enter your complete registration number when prompted. The script expects the CSV file in the same directory as `solution.py`.

### Jupyter notebook

Open `solution_new.ipynb` in Jupyter or VS Code and run its code cell. Keep the CSV in the notebook's current working directory; the notebook uses that directory for its input and output paths.

## What the pipeline does

- Cleans and prepares the interval-level electricity data and creates time-based features.
- Holds out personal records using `interval_id % 2500 == D`, where `D` is derived from the entered registration number.
- Splits the remaining records chronologically into training, validation, and test sets.
- Evaluates Linear Regression, Ridge Regression, and Decision Tree Regression for `Usage_kWh`.
- Evaluates Logistic Regression, Support Vector Machines, and Decision Tree Classification for peak-load detection.
- Fits preprocessing on training data and uses validation data for model and threshold selection.
- Reports model metrics, feature comparisons, and personal-holdout predictions.

The classification target marks `Maximum_Load` as a peak and treats `Light_Load` and `Medium_Load` as non-peak intervals. The script uses an assumed 5:1 missed-peak-to-false-alarm cost ratio because the assignment does not specify a numeric ratio. Review `FN_COST` and `FP_COST` in `solution.py` if your assignment requires different values.

## Generated files

Running the analysis creates an `OEL_outputs/` directory containing:

- `cleaned_data.csv` - cleaned dataset
- `individual_predictions.csv` - predictions for the personal holdout
- `results.json` - compact summary of the run and selected settings
- `solution.py` - a copy of the script, when available
- `plots/` - generated model and data visualizations

The generated directory is excluded from version control by `.gitignore`.

## Notes

- Keep the input CSV alongside the script or in the notebook's current working directory.
- Model results depend on the registration number, since it determines the personal holdout and some assigned settings.
- Personal-holdout metrics are based on a small number of records and should be interpreted cautiously.
- See `README_OEL.txt` for assignment-specific decisions and guidance on interpreting the results.
