# Bike-Sharing
This project focuses on predicting bike rental demand using the Bike Sharing Dataset. The workflow follows a complete machine learning pipeline including data exploration, preprocessing, model building, evaluation, and feature selection.

📂 Project Structure

EDA.ipynb → Exploratory Data Analysis (distributions, correlations, preprocessing, saving cleaned dataset).

modeling.ipynb → Model building, training, comparison of Decision Tree and Random Forest regressors, and feature importance analysis.

models.py → Reusable functions for:

One-Hot Encoding (OHE)

Scaling

Decision Tree model (with GridSearchCV)

Random Forest model (with GridSearchCV)

evaluation.py → Functions to plot:

Learning curves

Validation curves

feature_selection.py → Feature selection techniques:

Variance Inflation Factor (VIF)

Recursive Feature Elimination (RFE)

data/ → Contains original and processed datasets.

saved_models/ → Pickled models for later use.

⚙️ Methods Used

Data Preprocessing (encoding, scaling)

Feature Selection (VIF, RFE)

Model Training (Decision Tree, Random Forest)

Model Evaluation (R² scores, learning & validation curves)

Hyperparameter Tuning (GridSearchCV)

📊 Results

Compared Decision Tree vs. Random Forest performance

Analyzed feature importance to understand key drivers of bike demand
