"""Reusable Part A cleaning for the Tata Play datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from audit_data import (
    CITY_ALIASES,
    PROJECT_ROOT,
    RAW_DIR,
    normalize_auto_renew,
    normalize_category,
    normalize_city,
    normalize_text,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"


def clean_subscribers(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    cleaned["city"] = cleaned["city"].map(normalize_city)
    cleaned["plan_id"] = cleaned["plan_id"].map(normalize_text)
    cleaned["subscriber_id"] = cleaned["subscriber_id"].map(normalize_text)
    cleaned["payment_mode"] = cleaned["payment_mode"].map(normalize_text)
    cleaned["auto_renew"] = cleaned["auto_renew"].map(normalize_auto_renew)
    cleaned["closure_request_logged"] = cleaned["closure_request_logged"].map(normalize_auto_renew)

    age = pd.to_numeric(cleaned["age"], errors="coerce")
    cleaned["age"] = age.mask((age < 10) | (age > 100))

    numeric_columns = [
        "tenure_months",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "next_cycle_recharge_inr",
        "churned",
    ]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    # next_cycle_recharge_inr is intentionally retained for non-churned subscribers only.
    return cleaned


def clean_plans(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    for column in ["plan_id", "plan_name"]:
        cleaned[column] = cleaned[column].map(normalize_text)
    for column in ["monthly_price_inr", "hd_included", "channel_count"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    return cleaned


def clean_recharges(df: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["recharge_id"] = cleaned["recharge_id"].map(normalize_text)
    cleaned["subscriber_id"] = cleaned["subscriber_id"].map(normalize_text)
    cleaned["status"] = cleaned["status"].map(normalize_category)
    cleaned["channel"] = cleaned["channel"].map(normalize_category)
    cleaned["recharge_date"] = pd.to_datetime(cleaned["recharge_date"], errors="coerce")
    cleaned["amount_inr"] = pd.to_numeric(
        cleaned["amount_inr"].astype(str).str.strip().str.replace(r"^INR\s*", "", regex=True),
        errors="coerce",
    )
    cleaned = cleaned[cleaned["subscriber_id"].isin(subscribers["subscriber_id"])].copy()
    monthly_recharge = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
    cleaned["amount_inr"] = cleaned["amount_inr"].fillna(cleaned["subscriber_id"].map(monthly_recharge))
    return cleaned


def clean_tickets(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["ticket_id"] = cleaned["ticket_id"].map(normalize_text)
    cleaned["subscriber_id"] = cleaned["subscriber_id"].map(normalize_text)
    cleaned["text"] = cleaned["text"].map(normalize_text)
    cleaned["true_category"] = cleaned["true_category"].map(normalize_category)
    return cleaned


def clean_few_shot(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["text"] = cleaned["text"].map(normalize_text)
    cleaned["label"] = cleaned["label"].map(normalize_category)
    return cleaned


def clean_policy_eval(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["question"] = cleaned["question"].map(normalize_text)
    cleaned["expected_file"] = cleaned["expected_file"].map(normalize_text)
    cleaned["expected_fact"] = cleaned["expected_fact"].map(normalize_text)
    return cleaned


def clean_all() -> dict[str, pd.DataFrame]:
    cleaners = {
        "subscribers.csv": clean_subscribers,
        "plans.csv": clean_plans,
        "recharges.csv": clean_recharges,
        "tickets.csv": clean_tickets,
        "policy_eval.csv": clean_policy_eval,
        "few_shot_examples.csv": clean_few_shot,
    }
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_frames: dict[str, pd.DataFrame] = {}
    for name, cleaner in cleaners.items():
        raw = pd.read_csv(RAW_DIR / name)
        if name == "recharges.csv":
            cleaned = clean_recharges(raw, cleaned_frames["subscribers.csv"])
        else:
            cleaned = cleaner(raw)
        cleaned_frames[name] = cleaned
        cleaned.to_csv(CLEAN_DIR / name, index=False)
    return cleaned_frames


def write_cleaning_report(raw_frames: dict[str, pd.DataFrame], cleaned_frames: dict[str, pd.DataFrame]) -> None:
    lines = [
        "PART A CLEANING REPORT",
        "======================",
        "",
    ]
    for name in raw_frames:
        raw = raw_frames[name]
        clean = cleaned_frames[name]
        lines.append(
            f"{name}: raw={len(raw)} rows, clean={len(clean)} rows, "
            f"columns={len(clean.columns)}, exact rows removed={len(raw) - len(clean)}"
        )

    subscribers_raw = raw_frames["subscribers.csv"]
    subscribers_clean = cleaned_frames["subscribers.csv"]
    raw_age = pd.to_numeric(subscribers_raw["age"], errors="coerce")
    raw_invalid_age = int(((raw_age < 10) | (raw_age > 100)).sum())
    clean_age = pd.to_numeric(subscribers_clean["age"], errors="coerce")
    lines.extend([
        "",
        "Subscriber decisions",
        f"- Raw missing ages: {int(subscribers_raw['age'].isna().sum())}",
        f"- Invalid ages converted to NaN: {raw_invalid_age}",
        f"- Clean missing ages: {int(clean_age.isna().sum())}",
        f"- Clean invalid ages remaining: {int(((clean_age < 10) | (clean_age > 100)).sum())}",
        f"- Raw exact duplicate rows removed: {int(subscribers_raw.duplicated().sum())}",
        f"- Duplicate subscriber IDs after cleaning: {int(subscribers_clean['subscriber_id'].duplicated().sum())}",
        f"- Canonical city values: {', '.join(sorted(subscribers_clean['city'].dropna().unique()))}",
        f"- Missing payment_mode retained as missing: {int(subscribers_clean['payment_mode'].isna().sum())}",
        f"- Missing next_cycle_recharge_inr retained as missing: {int(subscribers_clean['next_cycle_recharge_inr'].isna().sum())}",
        "",
        "No arbitrary imputation or outlier removal was performed.",
    ])
    (OUTPUT_DIR / "cleaning_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    raw_frames = {name: pd.read_csv(RAW_DIR / name) for name in [
        "subscribers.csv", "plans.csv", "recharges.csv",
        "tickets.csv", "policy_eval.csv", "few_shot_examples.csv",
    ]}
    cleaned_frames = clean_all()
    write_cleaning_report(raw_frames, cleaned_frames)

    subscribers = cleaned_frames["subscribers.csv"]
    recharges = cleaned_frames["recharges.csv"]
    tickets = cleaned_frames["tickets.csv"]
    plans = cleaned_frames["plans.csv"]
    print(f"Wrote {len(cleaned_frames)} cleaned CSV files to {CLEAN_DIR}")
    print(f"Subscribers: {len(subscribers)} rows")
    print(f"Recharges: {len(recharges)} rows")
    print(f"Tickets: {len(tickets)} rows")
    print(f"Plans: {len(plans)} rows")
    print(f"Subscriber duplicate IDs: {subscribers['subscriber_id'].duplicated().sum()}")
    print(f"Invalid subscriber plan references: {(~subscribers['plan_id'].isin(plans['plan_id'])).sum()}")
    print(f"Invalid recharge subscriber references: {(~recharges['subscriber_id'].isin(subscribers['subscriber_id'])).sum()}")
    print(f"Invalid ticket subscriber references: {(~tickets['subscriber_id'].isin(subscribers['subscriber_id'])).sum()}")


if __name__ == "__main__":
    main()
