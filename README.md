# House Price Predictor

This project uses California census data from 1990 to predict the median house value for each district. The dataset contains 20,640 rows.

The project compares a Linear Regression baseline with Random Forest and Gradient Boosting models. A scikit-learn pipeline handles missing values, creates new features, and encodes the categorical location data.

## Results from the held-out test set

I set aside 20% of the data for testing.

| Model | CV R² (5-fold) | Train R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| Linear Regression (baseline) | 0.655 | 0.658 | 0.635 | $49,645 | $69,127 |
| Random Forest (100 trees) | 0.811 | 0.974 | 0.810 | $31,926 | $49,834 |
| Gradient Boosting | 0.835 | 0.883 | 0.837 | $30,579 | $46,260 |

### What I found

- Gradient Boosting gave the strongest results. Its predictions were off by about $30,600 on average.
- Random Forest scored 0.974 on the training data but 0.810 on the test data, which suggests that it overfit. Gradient Boosting generalized better.
- Median income, inland location, people per household, and longitude/latitude were the most useful features.
- The `results/` folder contains plots comparing predicted and actual prices and showing feature importance.

## What the pipeline does

- Replaces 207 missing `total_bedrooms` values with the median.
- Creates three district-level ratios: rooms per household, bedrooms per room, and people per household.
- Scales numeric features and one-hot encodes `ocean_proximity`.
- Uses five-fold cross-validation and a separate test set to report R², MAE, and RMSE.

## Things to keep in mind

- About 4.8% of the house values are capped at $500,000, so the model cannot predict values above that limit.
- Because the data comes from 1990, its predictions should not be treated as current market prices.
- The model settings have not been tuned, so there may be room to improve performance.

## Running the project

```bash
pip install -r requirements.txt
python train.py
```

The script usually takes about a minute to finish.

## Data
This project uses the California housing dataset from the 1990 US census (StatLib), as distributed in Aurélien Géron's `handson-ml2` repository: https://github.com/ageron/handson-ml2/tree/master/datasets/housing

## Built with

Python, scikit-learn, pandas, NumPy, and matplotlib
