# ModelLab · Supervised Learning Studio

An interactive supervised learning app with separate Regression and Classification pages. Choose regression for a numeric target or classification for a categorical/text target. Start with a generated demo dataset or upload a CSV, select features, tune a model, compare performance, and inspect predictions.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

5. Open the local address Streamlit prints in your browser.

Use the page menu in Streamlit to switch between **Regression** and **Classification**. `app.py` opens the Regression workspace; `pages/Classification.py` opens Classification. Both pages share the training and interface code in `app_core.py`.

## Features

- Generated linear and nonlinear regression demos plus binary and multiclass classification demos.
- CSV upload, target selection, and feature selection.
- A full column inventory with inferred type, model role, missing-cell count, and selected handling rule.
- Individual model training or side-by-side comparison on the same train/test split for either task.
- Tuning controls for polynomial degree, regularization, tree depth, forest size, SVR kernel, and KNN neighbors.
- Regression scores (R², MAE, RMSE) and classification scores (accuracy, weighted precision, weighted recall, weighted F1).
- Interactive regression plots, classification confusion matrix and class-count chart, prediction tables, and CSV downloads.
- Missing-value rules are chosen per selected feature: numeric mean, median, mode, or a custom number; text/category mode or a custom label; or dropping rows with missing feature values. Imputation is fitted on training rows only.
- Training results report the missing-value action and the fill value learned from the training split.
- After training, preview the model-ready dataset and download the filled CSV.
- Rows with a missing target are dropped because imputing a target would invent the answer used for learning.

## Included regression algorithms

Linear Regression, Polynomial Regression, Ridge, Lasso, SGD Regressor, Decision Tree Regressor, Random Forest Regressor, Extra Trees Regressor, Gradient Boosting Regressor, AdaBoost Regressor, Support Vector Regression, and K-Nearest Neighbors Regressor.

## Included classification algorithms

Logistic Regression, SGD Classifier, Decision Tree Classifier, Random Forest Classifier, Extra Trees Classifier, Gradient Boosting Classifier, AdaBoost Classifier, Support Vector Classifier, K-Nearest Neighbors Classifier, and Gaussian Naive Bayes.

Text/category **features** are imputed and one-hot encoded before training. Regression requires a numeric target; classification accepts category/text labels. Missing target labels are dropped rather than guessed.

## Developer profile

The left sidebar has an interactive developer card with a clickable email action and an expandable contact panel. Add an optional WhatsApp number/link or social links to `DEVELOPER_PROFILE` near the top of `app.py`. Only add contact details you intend to show to visitors, especially before publishing this repository publicly. No GitHub link is included in this section by default.
