# Model card: Amazon listing rating predictor

**Model version:** hgb-2026-12 · **Owner:** Person 3 · **Status:** final model for Submission 3

## Purpose
Estimates the average customer rating (1 to 5 stars) that a product listing is likely to receive, using listing details that exist before reviews do. The model shows which listing characteristics go with higher ratings. These are associations, not causes.

## Intended users
Sellers and category managers who want to compare listings. Not for brand-new listings or for products with fewer than 5 ratings.

## Data
- Source: Amazon product listings and ratings, 2023 snapshot of four categories: All Beauty, Industrial and Scientific, Musical Instruments, and Toys and Games. Reviews span 1996 to 2023.
- Products with fewer than 5 ratings were excluded (28.5% of products).
- Toys and Games is 59% of products, so results lean toward that category.
- Split: 80/20 train and test, stratified by category, seed 42. Training rows: 940,325. Test rows: 235,082.

## Model and settings
- HistGradientBoosting regressor inside a pipeline with the preprocessor (imputation, scaling, encoding).
- Tuned with randomized search: 12 settings, 5-fold cross-validation on a 200,000-row sample of the training set.
- Final settings: learning rate 0.1, 400 iterations, 31 max leaf nodes, minimum 100 samples per leaf, L2 regularization 0.0.
- Inputs: log price, log rating count, number of bullet points, number of description paragraphs, title length, number of categories, number of detail lines, has-price flag, price-is-from flag, category, main category, and store.
- Store is target-encoded with internal cross-fitting.
- Fitted on the full training set. Saved as models/rating_model.joblib, with settings in models/model_card.json (scikit-learn 1.7.2).

## Metrics on the test set (235,082 products)
| Model | RMSE (stars) | MAE (stars) | R2 |
|---|---|---|---|
| Predict-the-mean baseline | 0.509 | 0.395 | 0.00 |
| Tuned HistGradientBoosting | 0.437 | 0.321 | 0.264 |

The tuned model's RMSE is 14% lower than the baseline's.

Largest drivers (test permutation importance, increase in RMSE when the feature is shuffled): store 0.077, log rating count 0.018, has-price 0.006. Price adds only 0.001.

## Where it works and where it does not
- Error by category (test RMSE): Toys and Games 0.420, Musical Instruments 0.450, Industrial and Scientific 0.449, All Beauty 0.510 (the hardest).
- Low-rated products are overestimated. Residual = actual minus predicted. Products rated below 3 (4,608 rows) have a mean residual of -1.34. Products rated 3 to under 4 (47,349 rows) have -0.48. Products rated 4 and above (183,125 rows) have +0.16.
- The model plays it safe: predictions cluster near the average rating, so extreme ratings are hard to predict.

## Assumptions, constraints and biases
- Ratings come from self-selected reviewers and skew high (mean 4.27).
- Products with fewer than 5 ratings were excluded, so new and niche products are out of scope.
- The rating count is an input, so the model suits listings that already have some history.
- Brand is encoded from store names, which are not verified brands.
- The data is a 2023 snapshot. Results show associations, not causes.

## Use notes
Typical error is about 0.44 stars (test RMSE 0.437). Treat any single prediction as an estimate, not a guarantee.
