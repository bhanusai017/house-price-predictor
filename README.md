# House Price Predictor

A regression project that predicts the median house value of California districts from census data (20,640 rows, 1990 census).

It compares a Linear Regression baseline against a Random Forest and a Gradient Boosting model, using a scikit-learn pipeline that handles missing values, feature engineering and categorical encoding.

## Results (20% held-out test set)

| Model | CV R² (5-fold) | Train R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| Linear Regression (baseline) | 0.655 | 0.658 | 0.635 | $49,645 | $69,127 |
| Random Forest (100 trees) | 0.811 | 0.974 | 0.810 | $31,926 | $49,834 |
| Gradient Boosting | 0.835 | 0.883 | 0.837 | $30,579 | $46,260 |

**Findings**
- Gradient Boosting performed best, with predictions off by about $30,600 on average.
- The Random Forest scores 0.974 on training data but 0.810 on test data, a clear sign of overfitting. Gradient Boosting generalises better.
- The most important features were median income, an inland location, people per household, and longitude/latitude.
- Plots are saved in `results/`: predicted vs actual prices and feature importances.

## What the pipeline does
- Fills 207 missing `total_bedrooms` values with the median
- Creates new features: rooms per household, bedrooms per room, people per household
- Scales numeric features and one-hot encodes `ocean_proximity`
- Evaluates with 5-fold cross-validation and a separate test set (R², MAE, RMSE)

## Limitations
- House values are capped at $500,000 (about 4.8% of rows), so the model cannot predict above that
- The data is from 1990, so predictions do not reflect current prices
- Hyperparameters were not tuned, so there is room to improve

## Run it
```bash
pip install -r requirements.txt
python train.py
```
Takes about a minute.

## Data
California housing dataset from the 1990 US census (StatLib), as distributed in the `handson-ml2` repository by Aurélien Géron: https://github.com/ageron/handson-ml2/tree/master/datasets/housing

## Tech
Python, scikit-learn, pandas, NumPy, matplotlib
