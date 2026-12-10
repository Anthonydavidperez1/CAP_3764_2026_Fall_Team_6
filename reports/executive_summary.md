# Executive Summary Report

**Team Number:** 6  
**Date:** December 10, 2026  
**Subject:** Predicting Amazon Product Ratings from Listing Data: Final Model and Deployment

## Project Goal

Help sellers and category managers understand which listing characteristics go with higher customer ratings, and give them a tool to estimate a product's rating. We predicted a product's average star rating (1–5) from its listing, identified what matters most, and deployed the model as an application for single and batch predictions.

## Major Findings

We modeled 1,175,407 Amazon products with at least five ratings across four categories, comparing four regression models with 5-fold cross-validation.

**Table 1. Model Performance Comparison (5-Fold CV)**

| Model | RMSE (stars) | R² | Selected |
|---|---|---|---|
| Baseline (predict mean) | 0.508 | 0.00 | No |
| Ridge regression | 0.460 | 0.18 | No |
| Random Forest | 0.454 | 0.20 | No |
| Gradient Boosting | 0.452 | 0.21 | Yes |

As shown in Table 1, gradient boosting performed best. Tuned and scored once on the held-out test set, it reached RMSE 0.437 vs 0.509 for the baseline (14% lower error), MAE 0.321, R² 0.26.

Model comparison is shown in Figure 1. Listing details predict ratings only partly: most of what drives a rating, such as product quality, is not visible in the listing.

**Figure 1. Model Comparison (Cross-Validated RMSE)**

![Figure 1. Model Comparison (Cross-Validated RMSE)](figures/08_model_comparison.png)

Ratings skew high (mean 4.27), so errors are reported in stars against a predict-the-average baseline.

Error by category is summarized in Table 2; the deployed application is shown in Figure 2.

**Table 2. Test-Set Error by Category**

| Category | RMSE (stars) | Mean rating |
|---|---|---|
| All Beauty | 0.51 | 3.95 |
| Musical Instruments | 0.45 | 4.22 |
| Industrial & Scientific | 0.45 | 4.27 |
| Toys & Games | 0.42 | 4.32 |

All Beauty is least predictable. Errors center on zero in every category, but low-rated products are overestimated.

**Figure 2. Deployed Streamlit Application (Batch Prediction)**

*(Screenshot of the Streamlit batch-prediction page; run `streamlit run app/streamlit_app.py` to reproduce.)*

Feature importance is presented in Figure 3. Brand (store) is the strongest predictor (0.077-star error increase when shuffled), then rating volume (0.018); price barely matters (0.001).

**Figure 3. Feature Importance (Top Predictors)**

![Figure 3. Feature Importance (Top Predictors)](figures/11_feature_importance.png)

## Recommendations

1. Sellers should invest in brand reputation and product quality rather than price cuts.
2. Category managers should use the app's batch mode to screen catalogs, prioritizing All Beauty.
3. Confirm low-rated products through reviews and returns, since the model overestimates them.
4. Next, add review text and verified-purchase data, retrain on newer data, and host the app in the cloud.

## Analytical Overview

Data: Amazon Reviews 2023 metadata (McAuley Lab, UC San Diego) for four categories, 1,644,621 products after cleaning. Twelve features cover price, rating volume, listing completeness, category and brand. Data were split 80/20, stratified by category; preprocessing was fitted inside each fold to prevent leakage. Deployment: the tuned model is saved (4.4 MB) with a model card; a FastAPI service validates inputs and serves single, batch and CSV predictions, using the same feature code as training; a Streamlit app provides a form, CSV upload and download, and an insights page. Automated tests cover the API. Everything is reproducible from one Conda environment and one pipeline command.

## Risks and Limitations

Results show associations, not causes. Data are a 2023 snapshot of four categories; Toys & Games is 59% of products. Ratings come from self-selected reviewers. Products with fewer than five ratings (28.5%) were excluded, so the app is not for new listings. About half of products list no price. The model fits training data better than test (R² 0.39 vs 0.26), mostly through brand, and store names are not verified brands. The app runs locally; production use needs hosting and monitoring.
