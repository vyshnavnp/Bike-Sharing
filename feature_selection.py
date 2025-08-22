import pandas as pd
new_df = pd.read_csv("new_df.csv")

from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeRegressor

def VIF(data_x):
    vif_data = pd.DataFrame()
    vif_data['feature'] = data_x.columns
    # Convert boolean columns to integers
    data_x_numeric = data_x.astype(float)
    vif_data['VIF'] = [variance_inflation_factor(data_x_numeric.values, i)
                       for i in range(data_x_numeric.shape[1])]
    return vif_data

def run_RFE(new_X,new_y):
    dt = DecisionTreeRegressor(max_depth=5,min_samples_split=2,min_samples_leaf=1)
    rfe = RFE(dt, n_features_to_select=15)
    rfe.fit(new_X, new_y)
    rfe_cols = new_X.columns[rfe.support_]
    return rfe_cols
