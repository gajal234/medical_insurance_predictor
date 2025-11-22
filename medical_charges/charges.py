import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression 
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

df = pd.read_csv("D:\\ML\\Projects\\medical_charges\\insurance.csv")
num_col = ["age","bmi","children"]
cat_col = ["sex","smoker","region"]
for col in num_col:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    df[col] = np.where(
        df[col] < lower_limit, lower_limit,
        np.where(df[col] > upper_limit, upper_limit, df[col])
    )
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_col),
        ("cat", OneHotEncoder(), cat_col)
    ]
)
X = df.drop("charges",axis=1)
y = df["charges"]
def objective(trial):
    classifier = trial.suggest_categorical(
        "classifier",
        ["LinearRegression", "RandomForestRegressor", "SVR", "XGBRegressor"]
    )

    if classifier == "LinearRegression":
        params = {
            "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
        }
        model = LinearRegression(**params)

    elif classifier == "RandomForestRegressor":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 10, 100),
            "max_depth": trial.suggest_int("max_depth", 1, 10),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5), 
        }
        model = RandomForestRegressor(**params)

    elif classifier == "SVR":
        params = {
            "C": trial.suggest_float("C", 0.1, 10),
            "kernel": trial.suggest_categorical("kernel", ["linear", "poly", "rbf", "sigmoid"]),
        }
        model = SVR(**params)

    else:  
      
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 10, 100),
            "max_depth": trial.suggest_int("max_depth", 1, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 1),
        }
        model = XGBRegressor(**params)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
 
    score = r2_score(y_test, preds)

    return score

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

print(study.best_params)
print(study.best_value)

model = RandomForestRegressor(
    n_estimators=79,
    max_depth=7,
    min_samples_split=6,
    min_samples_leaf=3
)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])  
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
pipeline.fit(X_train, y_train)
preds = pipeline.predict(X_test)
print("Final R2 Score:", r2_score(y_test, preds))
pickle.dump(pipeline, open("D:\ML\Projects\medical_charges\pkl_file\medical_charges_model.pkl", "wb"))