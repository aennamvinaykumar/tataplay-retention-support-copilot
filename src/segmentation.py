# %%
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


subscribers_df = pd.read_csv(r"D:\Masai\capstone project\data\clean\subscribers.csv")

cluster_columns = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

cluster_data = subscribers_df[cluster_columns].copy()

scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

cluster_results = []

for k in range(2,9):
    kmeans = KMeans( n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(scaled_data)
    cluster_results.append({"k":k,"inertia":kmeans.inertia_, "Silhouette":silhouette_score(scaled_data,cluster_labels)})

cluster_results_df = pd.DataFrame(cluster_results)
print(cluster_results_df)
# %%Part c: Task 2 fit final K-means model

k_chosen = 3

final_kmeans = KMeans( n_clusters =k_chosen, random_state=42, n_init=10)

subscribers_df["cluster"]=final_kmeans.fit_predict( scaled_data)

segment_profile  = subscribers_df.groupby("cluster").agg(
    subscriber_count = ("subscriber_id", "count"),
    mean_tenure_months = ("tenure_months", "mean"),
    mean_hours_watched=("hours_watched_per_week","mean"),
    mean_monthly_recharge=("monthly_recharge_inr","mean"),
    churn_rate =("churned","mean")
).reset_index()

segment_profile["churn_rate"]=(
    segment_profile["churn_rate"]*100
)

print("\n Segment Profile:")
print(segment_profile)
# %%

segment_names = {
    0:"Premium",
    1:"Standard",
    2:"At-Risk"
}

subscribers_df["segment_name"]=(
    subscribers_df["cluster"].map(segment_names)
)

print("\n Segment names")
print(subscribers_df[["cluster","segment_name"]].drop_duplicates().sort_values("cluster"))

segments_output = subscribers_df[
    [
        "subscriber_id",
        "cluster",
        "segment_name",
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
        "churned"
    ]
]

segments_output.to_csv(
    r"D:\Masai\capstone project\outputs\segments.csv",
    index=False
)


print("\nSegments saved:",len(segments_output))


new_subscriber = pd.DataFrame({
    "tenure_months":[4],
    "hours_watched_per_week":[15],
    "monthly_recharge_inr":[520]
})


new_subscriber_scaled = scaler.transform(
    new_subscriber[cluster_columns]
)

new_cluster = final_kmeans.predict(
    new_subscriber_scaled
)[0]

new_segment_name = segment_names[new_cluster]

print("\n New subscriber Assignment")
print("Cluster:", new_cluster)
print("Segment:",new_segment_name)
# %%Part c Task 3 check collinearity

correlation_columns = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers_df[correlation_columns].corr()

print("\nHighly correlated pairs")

for first_column in correlation_columns:
    for second_column in correlation_columns:
        if first_column < second_column:
            correlation_value = correlation_matrix.loc[
                first_column,
                second_column
            ]

            if abs(correlation_value)>0.9:
                print(first_column,"and",second_column,":", round(correlation_value,3))
# %%task 3:spend model data

spend_features =[
    "age",
    "tenure_months",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

spend_data = subscribers_df[spend_features + ['next_cycle_recharge_inr']].dropna(subset = ["next_cycle_recharge_inr"])

x_spend = spend_data[spend_features]
y_spend = spend_data["next_cycle_recharge_inr"]

from sklearn.model_selection import train_test_split

x_spend_train, x_spend_test, y_spend_train, y_spend_test =(
    train_test_split(
        x_spend, y_spend, test_size=0.2, random_state=42
    )
)

print("\nSpend model split")
print("Training:",x_spend_train.shape, y_spend_train.shape)
print("Test:",x_spend_test.shape,y_spend_test.shape)
# %%compare regressin models

#train and compare rgression models

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


linear_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])


ridge_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])


lasso_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=0.1, max_iter=10000))
])

spend_models = {
    "Linear Regression": linear_model,
    "Ridge Regression": ridge_model,
    "Lasso Regression": lasso_model
}
spend_results =[]

for model_name, model in spend_models.items():
    model.fit(x_spend_train,y_spend_train)
    predictions = model.predict(x_spend_test)

    r2 = r2_score(y_spend_test,predictions)
    rmse = mean_squared_error(
        y_spend_test,
        predictions
    )**0.5


    spend_results.append({
        "model":model_name,
        "r2":r2,
        "rmse":rmse
    })

spend_results_df = pd.DataFrame(spend_results)

print("\nSpend model results")
print(spend_results_df)
# %%checking what reduced by lasso
# Check Lasso coefficients

lasso_coefficients = lasso_model.named_steps[
    "model"
].coef_

coefficient_table = pd.DataFrame({
    "feature": spend_features,
    "lasso_coefficient": lasso_coefficients
})

coefficient_table["absolute_coefficient"] = (
    coefficient_table["lasso_coefficient"].abs()
)

print("\nLasso coefficients")
print(
    coefficient_table.to_string(index=False)
)

print("\nFeatures removed by Lasso")

removed_features = coefficient_table[
    coefficient_table["absolute_coefficient"] < 0.000001
]

print(
    removed_features[
        ["feature", "lasso_coefficient"]
    ].to_string(index=False)
)

# %%
# Stability test for hours_watched_per_week coefficient

linear_hours_coefficients = []
ridge_hours_coefficients = []

for sample_number in range(5):
    sample_x = x_spend_train.sample(
        frac=0.8,
        random_state=sample_number
    )

    sample_y = y_spend_train.loc[sample_x.index]

    linear_model.fit(sample_x, sample_y)
    ridge_model.fit(sample_x, sample_y)

    hours_position = spend_features.index(
        "hours_watched_per_week"
    )

    linear_coefficient = (
        linear_model.named_steps["model"]
        .coef_[hours_position]
    )

    ridge_coefficient = (
        ridge_model.named_steps["model"]
        .coef_[hours_position]
    )

    linear_hours_coefficients.append(
        linear_coefficient
    )

    ridge_hours_coefficients.append(
        ridge_coefficient
    )


linear_coefficient_std = (
    pd.Series(linear_hours_coefficients)
    .std(ddof=0)
)

ridge_coefficient_std = (
    pd.Series(ridge_hours_coefficients)
    .std(ddof=0)
)

print("\nCoefficient stability")
print(
    "Linear Regression hours coefficient standard deviation:",
    linear_coefficient_std
)
print(
    "Ridge Regression hours coefficient standard deviation:",
    ridge_coefficient_std
)
# %%part c Tassk 4 revenue at risk

ridge_model.fit(x_spend_train,y_spend_train)

test_scores = pd.read_csv( r"D:\Masai\capstone project\outputs\test_scores.csv")

test_subscribers = subscribers_df.merge(
    test_scores[
        [
            "subscriber_id",
            "churn_probability"
        ]
    ],
    on = "subscriber_id",
    how="inner"
)

test_subscribers["predicted_next_recharge"] = (
    ridge_model.predict(
        test_subscribers[spend_features]
    )
)

test_subscribers['revenue_at_risk']=(
    test_subscribers['churn_probability']* test_subscribers["predicted_next_recharge"]
)

retention_priority = ( test_subscribers.sort_values(
    "revenue_at_risk",
    ascending=False
).head(15)
)

print("\nTop 15 subscribers by revenue at risk")
print(retention_priority[
    [
        "subscriber_id",
            "churn_probability",
            "predicted_next_recharge",
            "revenue_at_risk",
            "churned"
    ]
].to_string(index=False)
)

retention_priority.to_csv(
    r"D:\Masai\capstone project\outputs\retention_priority.csv",
    index=False
)

print("\n Retention priority rows:",len(retention_priority)
      )
# %%
