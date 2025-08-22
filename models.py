import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, ShuffleSplit
from sklearn.ensemble import RandomForestRegressor

def OHE(X_train,X_test,cats,nums):
    # Encode only on train
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_train_encoded = pd.DataFrame(
        encoder.fit_transform(X_train[cats]),
        columns=encoder.get_feature_names_out(cats),
        index=X_train.index
    )

    X_test_encoded = pd.DataFrame(
        encoder.transform(X_test[cats]),
        columns=encoder.get_feature_names_out(cats),
        index=X_test.index
    )

    # Keep numeric columns as is
    X_train = pd.concat([X_train[nums], X_train_encoded], axis=1)
    X_test = pd.concat([X_test[nums], X_test_encoded], axis=1)

    return X_train, X_test

def Scaler(X_train,X_test,nums):
    scaler = StandardScaler()
    X_train[nums] = scaler.fit_transform(X_train[nums])
    X_test[nums] = scaler.transform(X_test[nums])
    return X_train, X_test


def DecisionTreeModel(X,y):
    cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=42)
    tree_regressor = DecisionTreeRegressor()
    param_grid = {
      'max_depth': range(1,7),

    }
    grid = GridSearchCV(estimator=tree_regressor, param_grid=param_grid, cv=cv, scoring='r2')
    model = grid.fit(X, y)

    return model

def RandomForestModel(X,y):
   cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=42)
   rf_regressor = RandomForestRegressor()
   param_grid = {
       'n_estimators' : [5,10,50,100,200],
       'max_depth' : range(1,11)
   }

   grid = GridSearchCV(estimator=rf_regressor, param_grid=param_grid, cv=cv, scoring='r2')
   model = grid.fit(X,y)

   return model