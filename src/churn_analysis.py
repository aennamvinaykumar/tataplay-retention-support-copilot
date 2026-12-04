# %%
import pandas as pd
subscribers_df = pd.read_csv(r'D:\Masai\capstone project\data\clean\subscribers.csv')
print(subscribers_df.head())
print(subscribers_df.shape)
print(subscribers_df.columns)
print(subscribers_df.dtypes)
print(subscribers_df.isnull().sum())

# %%
# Part B — Task 2A: recharge-history features
recharges_df = pd.read_csv(r'D:\Masai\capstone project\data\clean\recharges.csv')
recharges_df['recharge_date'] = pd.to_datetime(recharges_df['recharge_date'])

observation_end = pd.Timestamp('2026-03-31')
observation_start = observation_end - pd.DateOffset(months=6) + pd.Timedelta(days=1)
recharges_6m = recharges_df[
    recharges_df['recharge_date'].between(observation_start, observation_end)
].copy()

successful_6m = recharges_6m[recharges_6m['status'] == 'success']
failed_6m = recharges_6m[recharges_6m['status'] == 'failed']

recharge_features = subscribers_df[['subscriber_id']].copy()
success_counts = successful_6m.groupby('subscriber_id').size()
failed_counts = failed_6m.groupby('subscriber_id').size()
recharge_features['n_success_6m'] = recharge_features['subscriber_id'].map(success_counts)
recharge_features['n_failed_6m'] = recharge_features['subscriber_id'].map(failed_counts)

last_successful_recharge = successful_6m.groupby('subscriber_id')['recharge_date'].max()
recharge_features['recency_days'] = (
    observation_end - recharge_features['subscriber_id'].map(last_successful_recharge)
).dt.days

recharge_features[['n_success_6m', 'n_failed_6m']] = (
    recharge_features[['n_success_6m', 'n_failed_6m']].fillna(0).astype(int)
)
subscribers_df = subscribers_df.merge(recharge_features, on='subscriber_id', how='left')

print(recharge_features[['n_success_6m', 'n_failed_6m', 'recency_days']].head())
print('Missing recency_days:', recharge_features['recency_days'].isna().sum())

# %%
#Churn counts
churn_counts =subscribers_df['churned'].value_counts()
print(churn_counts)

# %%
#churn percentage
churn_percentage = subscribers_df['churned'].value_counts(normalize=True) *100
print(churn_percentage)
# %%
print(subscribers_df['closure_request_logged'].value_counts(dropna=False))
print(subscribers_df['closure_request_logged'].describe())

# %%
print(subscribers_df.groupby('churned')['next_cycle_recharge_inr'].agg(['count','mean','median']))

print(pd.crosstab(subscribers_df['churned'],subscribers_df['next_cycle_recharge_inr'].isnull()))

print(pd.crosstab(subscribers_df['churned'],subscribers_df['next_cycle_recharge_inr'].isnull(),margins = True))
# %%
# explore legitimate columns
cat_columns = [
    'city','plan_id','payment_mode','auto_renew'
]
for col in cat_columns:
    print(f"columns: {col}")
    print(subscribers_df[col].value_counts(dropna=False))
# %%
# categorial features vs churned
print(subscribers_df.groupby('city')['churned'].agg('mean') * 100)
# %%
# plan_id vs churned
print(subscribers_df.groupby('plan_id')['churned'].agg('mean')*100)
# %%
#payment mode vs churned
print(subscribers_df.groupby('payment_mode',dropna = False)['churned'].mean()*100)

# %%
#auto renew vs churned
print(subscribers_df.groupby('auto_renew',dropna = False)['churned'].mean()*100)
# %%
# numerical features vs churned
#tenure_months vs churned
print(subscribers_df.groupby('churned')['tenure_months'].agg(['mean','median','min','max']))
# %%
# monthly_recharge_inr vs churned
print(subscribers_df.groupby('churned')[['monthly_recharge_inr','support_calls_90d','hours_watched_per_week']].describe())
# %%
#churn prediction
#creating X and y
feature_columns = [
    "age",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
    "tenure_months",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]
x = subscribers_df[feature_columns]
print(x.shape)
y = subscribers_df['churned']
print(y.shape)
# %%
#Train Validation Test Split
from sklearn.model_selection import train_test_split
x_remaining, x_test, y_remaining, y_test = train_test_split(
    x, y, test_size=0.2, stratify=y, random_state=42
)
x_train, x_validation, y_train, y_validation = train_test_split(
    x_remaining, y_remaining, test_size=0.25,
    stratify=y_remaining, random_state=42
)
# %%
print('Training:', x_train.shape, y_train.shape)
print('Validation:', x_validation.shape, y_validation.shape)
print('Test:', x_test.shape, y_test.shape)

# %%
leakage_columns = [ "next_cycle_recharge_inr","closure_request_logged"]
features_with_leakage = subscribers_df[ feature_columns+leakage_columns]
features_wtihout_leakage = subscribers_df[feature_columns]



# %% preprocessing and leakage experiment

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def create_preprocessor(numeric_features, categorical_features):
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_features
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_features
            )
        ]
    )


def evaluate_model(model_name, model, x_train_data, x_validation_data):
    model.fit(x_train_data, y_train)
    validation_predictions = model.predict(x_validation_data)

    print("\n", model_name)
    print("Confusion matrix:")
    print(confusion_matrix(y_validation, validation_predictions))
    print("Accuracy:", accuracy_score(y_validation, validation_predictions))
    print("Precision:", precision_score(y_validation, validation_predictions))
    print("Recall:", recall_score(y_validation, validation_predictions))
    print("F1 score:", f1_score(y_validation, validation_predictions))


leakage_columns = [
    "next_cycle_recharge_inr",
    "closure_request_logged"
]

features_with_leakage = subscribers_df[
    feature_columns + leakage_columns
]

x_train_with_leakage = features_with_leakage.loc[x_train.index]
x_validation_with_leakage = features_with_leakage.loc[x_validation.index]

x_train_without_leakage = x_train
x_validation_without_leakage = x_validation


numeric_features_with_leakage = [
    "age",
    "tenure_months",
    "add_on_count",
    "monthly_recharge_inr",
    "support_calls_90d",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
    "next_cycle_recharge_inr"
]

categorical_features_with_leakage = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
    "closure_request_logged"
]

numeric_features_without_leakage = [
    "age",
    "tenure_months",
    "add_on_count",
    "monthly_recharge_inr",
    "support_calls_90d",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features_without_leakage = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


preprocessor_with_leakage = create_preprocessor(
    numeric_features_with_leakage,
    categorical_features_with_leakage
)

preprocessor_without_leakage = create_preprocessor(
    numeric_features_without_leakage,
    categorical_features_without_leakage
)
preprocessor_without_leakage.fit(x_train_without_leakage, y_train)
print("Median age:", preprocessor_without_leakage.named_transformers_["numeric"].named_steps["imputer"].statistics_[0])
print("Preprocessed training columns:", preprocessor_without_leakage.transform(x_train_without_leakage).shape[1])


model_with_leakage = Pipeline([
    ("preprocessor", preprocessor_with_leakage),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

evaluate_model(
    "Random Forest with leakage columns",
    model_with_leakage,
    x_train_with_leakage,
    x_validation_with_leakage
)


model_without_leakage = Pipeline([
    ("preprocessor", preprocessor_without_leakage),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

evaluate_model(
    "Random Forest without leakage columns",
    model_without_leakage,
    x_train_without_leakage,
    x_validation_without_leakage
)


# Task 4: baselines and tree depth
majority_model = DummyClassifier(strategy="most_frequent")
majority_model.fit(x_train, y_train)
majority_predictions = majority_model.predict(x_validation)
print("\nMajority baseline")
print("Accuracy:", accuracy_score(y_validation, majority_predictions))


logistic_model = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features_without_leakage,
        categorical_features_without_leakage
    )),
    ("model", LogisticRegression(max_iter=1000))
])
evaluate_model(
    "Logistic Regression",
    logistic_model,
    x_train_without_leakage,
    x_validation_without_leakage
)


tree_model = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features_without_leakage,
        categorical_features_without_leakage
    )),
    ("model", DecisionTreeClassifier(random_state=42))
])
evaluate_model(
    "Unrestricted Decision Tree",
    tree_model,
    x_train_without_leakage,
    x_validation_without_leakage
)


print("\nDecision tree depth results")
for depth in range(1, 11):
    depth_model = Pipeline([
        ("preprocessor", create_preprocessor(
            numeric_features_without_leakage,
            categorical_features_without_leakage
        )),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])
    depth_model.fit(x_train_without_leakage, y_train)
    depth_predictions = depth_model.predict(x_validation_without_leakage)
    print(
        "Depth:", depth,
        "Training accuracy:", depth_model.score(x_train_without_leakage, y_train),
        "Validation F1:", f1_score(y_validation, depth_predictions)
    )
# %%task 5:cross validation and grid search
 
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cross_validation = StratifiedKFold(
    n_splits = 5,
    shuffle=True,
    random_state=42
)

logistic_pipeline = Pipeline([
    ( "preprocessor", create_preprocessor(numeric_features_without_leakage,categorical_features_without_leakage)),
    ("model",LogisticRegression(max_iter=1000))
])

logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

logistic_grid = GridSearchCV(
    logistic_pipeline,
    logistic_parameters,
    cv=cross_validation,
    scoring="f1",
    n_jobs=-1
)

logistic_grid.fit(x_train_without_leakage, y_train)

print("\nLogistic regression grid search")
print("Best Parameters:", logistic_grid.best_params_)
print("Best mean Cv F1:", logistic_grid.best_score_)
print("Best CV F1 standard deviation:",
      logistic_grid.cv_results_["std_test_score"][logistic_grid.best_index_])

# %%
forest_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features_without_leakage, categorical_features_without_leakage
    )),
    (
        "model", RandomForestClassifier(random_state=42)
    )
])

forest_parameters = {
    "model__max_depth":[4,6,8],
    "model__max_features":[3,5,7],
    "model__n_estimators":[50,100,150]
}

forest_grid = GridSearchCV(
    forest_pipeline,
    forest_parameters,
    cv=cross_validation,
    scoring="f1",
    n_jobs=-1
)

forest_grid.fit(x_train_without_leakage,y_train)

print("\n Random Forest Grid Search")
print("Best Parameters:",forest_grid.best_params_)
print("Best mean Cv F1:", forest_grid.best_score_)
print("Best CV F1 standard deviation:", forest_grid.cv_results_["std_test_score"][forest_grid.best_index_])

# %% task 6 : choose threshold by cost

# %% Task 6: choose threshold by cost

import numpy as np


def calculate_cost(actual_values, predicted_values):
    missed_churners = ((actual_values == 1) & (predicted_values == 0)).sum()
    unnecessary_offers = ((actual_values == 0) & (predicted_values == 1)).sum()

    total_cost = (
        missed_churners * 1200
        + unnecessary_offers * 300
    )

    return total_cost, missed_churners, unnecessary_offers


thresholds = np.arange(0.10, 0.91, 0.05)

logistic_validation_probability = logistic_grid.best_estimator_.predict_proba(
    x_validation_without_leakage
)[:, 1]

forest_validation_probability = forest_grid.best_estimator_.predict_proba(
    x_validation_without_leakage
)[:, 1]


print("\nLogistic Regression threshold results")

best_logistic_cost = None
best_logistic_threshold = None

for threshold in thresholds:
    predictions = (
        logistic_validation_probability >= threshold
    ).astype(int)

    cost, missed, unnecessary = calculate_cost(
        y_validation,
        predictions
    )

    print(
        "Threshold:", round(threshold, 2),
        "Cost:", cost,
        "Missed:", missed,
        "Unnecessary:", unnecessary
    )

    if best_logistic_cost is None or cost < best_logistic_cost:
        best_logistic_cost = cost
        best_logistic_threshold = threshold


print("Best Logistic threshold:", best_logistic_threshold)
print("Best Logistic validation cost:", best_logistic_cost)


print("\nRandom Forest threshold results")

best_forest_cost = None
best_forest_threshold = None

for threshold in thresholds:
    predictions = (
        forest_validation_probability >= threshold
    ).astype(int)

    cost, missed, unnecessary = calculate_cost(
        y_validation,
        predictions
    )

    print(
        "Threshold:", round(threshold, 2),
        "Cost:", cost,
        "Missed:", missed,
        "Unnecessary:", unnecessary
    )

    if best_forest_cost is None or cost < best_forest_cost:
        best_forest_cost = cost
        best_forest_threshold = threshold


print("Best Random Forest threshold:", best_forest_threshold)
print("Best Random Forest validation cost:", best_forest_cost)

# %% Task 6b: evaluate the selected model on the test set once

selected_model = forest_grid.best_estimator_
selected_threshold = 0.20

test_probability = selected_model.predict_proba(
    x_test
)[:, 1]

test_predictions = (
    test_probability >= selected_threshold
).astype(int)

test_cost, test_missed, test_unnecessary = calculate_cost(
    y_test,
    test_predictions
)

print("\nFinal Random Forest test results")
print("Threshold:", selected_threshold)
print("Confusion matrix:")
print(confusion_matrix(y_test, test_predictions))
print("Recall:", recall_score(y_test, test_predictions))
print("F1 score:", f1_score(y_test, test_predictions))
print("Missed churners:", test_missed)
print("Unnecessary offers:", test_unnecessary)
print("Total cost:", test_cost)

# %% Task 7: explain, save and reload the final model

import joblib


preprocessor = selected_model.named_steps["preprocessor"]
forest = selected_model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
feature_importance = forest.feature_importances_

feature_importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": feature_importance
})

feature_importance_table = feature_importance_table.sort_values(
    "importance",
    ascending=False
)

print("\nTop 5 features")
print(feature_importance_table.head(5).to_string(index=False))


model_path = r"D:\Masai\capstone project\outputs\churn_model.joblib"

joblib.dump(
    {
        "model": selected_model,
        "threshold": selected_threshold
    },
    model_path
)

print("\nModel saved:", model_path)


saved_model = joblib.load(model_path)

reloaded_model = saved_model["model"]
reloaded_threshold = saved_model["threshold"]

reloaded_probability = reloaded_model.predict_proba(
    x_test
)[:, 1]

reloaded_predictions = (
    reloaded_probability >= reloaded_threshold
).astype(int)

print(
    "Reloaded predictions match:",
    (reloaded_predictions == test_predictions).all()
)


test_scores = subscribers_df.loc[
    x_test.index,
    ["subscriber_id"]
].copy()

test_scores["churn_probability"] = test_probability
test_scores["predicted_churn"] = test_predictions
test_scores["actual_churned"] = y_test.values

test_scores.to_csv(
    r"D:\Masai\capstone project\outputs\test_scores.csv",
    index=False
)

print("Test scores rows:", len(test_scores))

# Logistic Regression coefficient explanation

logistic_model = logistic_grid.best_estimator_

logistic_preprocessor = logistic_model.named_steps["preprocessor"]
logistic_classifier = logistic_model.named_steps["model"]

logistic_feature_names = (
    logistic_preprocessor.get_feature_names_out()
)

logistic_coefficients = logistic_classifier.coef_[0]

coefficient_table = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": logistic_coefficients
})

coefficient_table["absolute_value"] = (
    coefficient_table["coefficient"].abs()
)

coefficient_table = coefficient_table.sort_values(
    "absolute_value",
    ascending=False
)

print("\nLogistic Regression coefficients")
print(
    coefficient_table[
        ["feature", "coefficient"]
    ].head(10).to_string(index=False)
)
# %%
