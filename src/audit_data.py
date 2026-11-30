from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

subscribers_df = pd.read_csv(RAW_DIR / "subscribers.csv")
print(subscribers_df.shape)
print("\nColumns names:",subscribers_df.columns.tolist())
print("\nData Information:",subscribers_df.info())
print("\n null values:\n",subscribers_df.isnull().sum())

print("\nDuplicated rows:",subscribers_df.duplicated().sum())
print("\nDuplicated subscriber Id:",subscribers_df["subscriber_id"].duplicated().sum())

clean_subscribers_df = subscribers_df.drop_duplicates()
print("\nDuplicated rows after cleaning:",clean_subscribers_df.duplicated().sum())
print("\noriginal shape:",subscribers_df.shape)
print("\ncleaned shape:",clean_subscribers_df.shape)
print("\nDuplicated subscriber Id after cleaning:",clean_subscribers_df["subscriber_id"].duplicated().sum())

print("\nAge range:",clean_subscribers_df["age"].min(), clean_subscribers_df["age"].max())

print("Missing ages BEFORE:", clean_subscribers_df["age"].isna().sum())

invalid_mask = (
    (clean_subscribers_df["age"] < 18) |
    (clean_subscribers_df["age"] > 100)
)

print("Invalid age records BEFORE:", invalid_mask.sum())
print("Invalid age values:", clean_subscribers_df.loc[invalid_mask, "age"].tolist())

clean_subscribers_df.loc[((clean_subscribers_df["age"]<18) | (clean_subscribers_df["age"]>100)),"age"] = np.nan
print("\nMissing ages after cleaning:",clean_subscribers_df["age"].isnull().sum())
print("\nInvalid ages after cleaning:",clean_subscribers_df.loc[((clean_subscribers_df["age"]<18) | (clean_subscribers_df["age"]>100)),"age"].sum())

print("Rows:", len(clean_subscribers_df))
print("Missing ages:", clean_subscribers_df["age"].isna().sum())

invalid_mask = (
    (clean_subscribers_df["age"] < 18) |
    (clean_subscribers_df["age"] > 100)
)
print("Remaining invalid ages:", invalid_mask.sum())

print("\n categorical columns:",clean_subscribers_df.select_dtypes(include=['object']).columns.tolist())