# How Does Car Engine Size Affect Fuel Efficiency?

BE 2100 (Basic Engineering III: Probability and Statistics in Engineering) group project, Wayne State University, Fall 2026.

We use the Auto MPG dataset (398 cars, model years 1970–1982) to study how engine size (cylinders, displacement, horsepower, weight) affects fuel efficiency (MPG). We look at Model Year first, so the effect of newer cars can be separated from the effect of engine size.

## Files

| File | What it is |
|------|------------|
| `mpg_analysis.py` | Complete Python code for the analysis. Every number and figure in the report comes from this script. |
| `auto-mpg.csv` | The dataset (from Kaggle / UCI Machine Learning Repository). |
| `figures/` | The 11 figures used in the report. The script recreates them each time it runs. |

## How to run

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it.
2. Open the folder in PyCharm (or any Python 3 IDE).
3. Install the packages once:
   ```
   pip install pandas numpy scipy statsmodels scikit-learn matplotlib seaborn
   ```
4. Run `mpg_analysis.py`. Results print in the console, and each figure is displayed and saved to `figures/`.

Keep `auto-mpg.csv` in the same folder as the script.

## What the script does

1. **Load and clean:** fix the 6 missing horsepower values (392 cars remain), add weight in kg, the full year, and region names.
2. **Summary statistics:** `describe()`, `groupby()`, correlations.
3. **Visualization:** histogram, count/bar/box plots, scatter plots, correlation heatmap, MPG by model year.
4. **Confidence intervals:** 95% t intervals for mean MPG overall, by cylinder count and by region.
5. **Hypothesis tests:** one-sample and pooled two-sample t-tests (reject H0 if P < 0.05).
6. **ANOVA:** MPG across 4, 6 and 8 cylinders, with Tukey's test.
7. **Regression:** Model Year alone, then engine-size variables added; final model MPG ~ weight + year + origin (R² = 0.819).
8. **Predictive modeling:** linear regression vs. decision tree on a 80/20 train/test split.
