import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, mean_squared_error

df = joblib.load('cleaned_dataframe.pkl')
x = df.drop(columns=['Rating'])
y = df['Rating']

# splitting the dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# xgboost features
xg_feature_model = XGBRegressor(random_state=42)
xg_feature_model.fit(x_train, y_train)
xg_feature_importance = xg_feature_model.feature_importances_
xg_feature_series = pd.Series(xg_feature_importance, index=x_train.columns).sort_values(ascending=False)
xg_features = xg_feature_series.head(10).index.tolist()

# training the xgboost model
xgboost_model = XGBRegressor(n_estimators=200, learning_rate=0.2, random_state=42)
xgboost_model.fit(x_train[xg_features], y_train)
xg_predictions = xgboost_model.predict(x_test[xg_features])

# xgboost metrics
xg_r2 = r2_score(y_test, xg_predictions)
xg_mae = mean_absolute_error(y_test, xg_predictions)
xg_mse = mean_squared_error(y_test, xg_predictions)

# printing the metrics
print(f"xg_r2={xg_r2}")
print(f"xg_mae={xg_mae}")
print(f"xg_mse={xg_mse}\n")

# adaboost features
ad_feature_model = AdaBoostRegressor(random_state=42)
ad_feature_model.fit(x_train, y_train)
ad_feature_importance = ad_feature_model.feature_importances_
ad_feature_series = pd.Series(ad_feature_importance, index=x_train.columns).sort_values(ascending=False)
ad_features = ad_feature_series.head(10).index.tolist()

# Adaboost model
ad_model = AdaBoostRegressor(n_estimators=200, learning_rate=0.2, random_state=42)
ad_model.fit(x_train[ad_features], y_train)
ad_predictions = ad_model.predict(x_test[ad_features])

# Adaboost metrics
ad_r2 = r2_score(y_test, ad_predictions)
ad_mae = mean_absolute_error(y_test, ad_predictions)
ad_mse = mean_squared_error(y_test, ad_predictions)

# printing the metrics
print(f"ad_r2={ad_r2}")
print(f"ad_mae={ad_mae}")
print(f"ad_mse={ad_mse}\n")



# Linear regression model
cor = df.corr()['Rating'].abs().sort_values(ascending=False).drop('Rating')
linear_features = cor.head(10).index.tolist()

linear_model = LinearRegression()
linear_model.fit(x_train[linear_features], y_train)
linear_predictions = linear_model.predict(x_test[linear_features])

# Linear Regression metrics
li_r2 = r2_score(y_test, linear_predictions)
li_mae = mean_absolute_error(y_test, linear_predictions)
li_mse = mean_squared_error(y_test, linear_predictions)

# printing the metrics
print(f"Li_r2={li_r2}")
print(f"Li_mae={li_mae}")
print(f"Li_mse={li_mse}\n")


# ridge regularization
ridge_model = Ridge(alpha=0.2, random_state=42)
ridge_model.fit(x_train[linear_features], y_train)
ridge_predictions = ridge_model.predict(x_test[linear_features])

# Ridge Regularization metrics
ridge_r2 = r2_score(y_test, ridge_predictions)
ridge_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_mse = mean_squared_error(y_test, ridge_predictions)

# printing the metrics
print(f"Ridge_r2={ridge_r2}")
print(f"Ridge_mae={ridge_mae}")
print(f"Ridge_mse={ridge_mse}\n")

# lasso regularization
lasso_model = Lasso(alpha=0.2, random_state=42)
lasso_model.fit(x_train, y_train)
selected_features = x_train.columns[lasso_model.coef_ != 0].tolist()
lasso_features = x_train.columns[lasso_model.coef_ != 0].tolist()

lasso_model.fit(x_train[lasso_features], y_train)
lasso_predictions = lasso_model.predict(x_test[lasso_features])

# Ridge Regularization metrics
lasso_r2 = r2_score(y_test, lasso_predictions)
lasso_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_mse = mean_squared_error(y_test, lasso_predictions)

# printing the metrics
print(f"Lasso_r2={lasso_r2}")
print(f"Lasso_mae={lasso_mae}")
print(f"Lasso_mse={lasso_mse}\n")


# Random forest
random_forest_model = RandomForestRegressor(n_estimators=200, random_state=42)
random_forest_model.fit(x_train[xg_features], y_train)
random_forest_predictions = random_forest_model.predict(x_test[xg_features])


# Random forest metrics
rf_r2 = r2_score(y_test, random_forest_predictions)
rf_mae = mean_absolute_error(y_test, random_forest_predictions)
rf_mse = mean_squared_error(y_test, random_forest_predictions)

# printing the metrics
print(f"Lasso_r2={rf_r2}")
print(f"Lasso_mae={rf_mae}")
print(f"Lasso_mse={rf_mse}\n")

def select_and_save_best(models, X, y):
    """Selects and saves the best model+features in 5 lines"""
    rmse = make_scorer(lambda y, p: np.sqrt(mean_squared_error(y, p)))
    best = min(models, key=lambda m: cross_val_score(m[1], X[m[2]], y, cv=5, scoring=rmse).mean())
    joblib.dump(best[1], 'model.pkl')  # Save model
    joblib.dump(best[2], 'features.pkl')  # Save features
    return best[0]  # Return best model name

# Usage (single call does everything)
best_model_name = select_and_save_best([
    ('XGBoost', xgboost_model, xg_features),
    ('AdaBoost', ad_model, ad_features),
    ('Linear', linear_model, linear_features),
    ('Ridge', ridge_model, linear_features),
    ('Lasso', lasso_model, lasso_features),
    ('RandomForest', random_forest_model, xg_features)
], x_train, y_train)

print(f"Saved best model: {best_model_name}")

# graphical comparison
fig, ax = plt.subplots(2, 3)
ax[0, 0].set_xlabel('Actual Values')
ax[0, 0].set_ylabel('predicted Values')
ax[0, 0].set_title('Xgboost Model(Actual Vs Predicted)', color='red')
ax[0, 0].plot(y_test, xg_predictions, color='green', label='xgboost accuracy')
ax[0, 0].legend()


ax[0, 1].set_xlabel('Actual Values')
ax[0, 1].set_ylabel('predicted Values')
ax[0, 1].set_title('Adaboost Model(Actual Vs Predicted)', color='red')
ax[0, 1].plot(y_test, ad_predictions, color='green', label='Adaboost accuracy')
ax[0, 1].legend()

ax[0, 2].set_xlabel('Actual Values')
ax[0, 2].set_ylabel('predicted Values')
ax[0, 2].set_title('Linear Model(Actual Vs Predicted)', color='red')
ax[0, 2].plot(y_test, linear_predictions, color='green', label='Linear accuracy')
ax[0, 2].legend()

ax[1, 0].set_xlabel('Actual Values')
ax[1, 0].set_ylabel('predicted Values')
ax[1, 0].set_title('Ridge model(Actual Vs Predicted)', color='red')
ax[1, 0].plot(y_test, ridge_predictions, color='green', label='Ridge accuracy')
ax[1, 0].legend()


ax[1, 1].set_xlabel('Actual Values')
ax[1, 1].set_ylabel('predicted Values')
ax[1, 1].set_title('Lasso model(Actual Vs Predicted)', color='red')
ax[1, 1].plot(y_test, lasso_predictions, color='green', label='Lasso accuracy')
ax[1, 1].legend()

ax[1, 2].set_xlabel('Actual Values')
ax[1, 2].set_ylabel('predicted Values')
ax[1, 2].set_title('Random Forest(Actual Vs Predicted)', color='red')
ax[1, 2].plot(y_test, random_forest_predictions, color='green', label='Random Forest accuracy')
ax[1, 2].legend()


plt.tight_layout()
plt.show()