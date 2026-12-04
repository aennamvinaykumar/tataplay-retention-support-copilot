"""Part A: audit raw data and referential relationships.

Run from the project root:
    python src/audit_data.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

CITY_ALIASES = {
    "bombay": "Mumbai",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "mumbai": "Mumbai",
    "pune": "Pune",
}

YES_VALUES = {"yes", "y", "true", "1"}
NO_VALUES = {"no", "n", "false", "0"}


def normalize_text(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    return text if text else np.nan


def normalize_city(value: object) -> object:
    text = normalize_text(value)
    if pd.isna(text):
        return np.nan
    return CITY_ALIASES.get(str(text).casefold(), str(text).title())


def normalize_auto_renew(value: object) -> object:
    text = normalize_text(value)
    if pd.isna(text):
        return np.nan
    folded = str(text).casefold()
    if folded in YES_VALUES:
        return "Yes"
    if folded in NO_VALUES:
        return "No"
    return str(text)


def normalize_category(value: object) -> object:
    text = normalize_text(value)
    return str(text).casefold() if not pd.isna(text) else np.nan


def numeric_outside(df: pd.DataFrame, column: str, lower: float, upper: float) -> pd.Series:
    value = pd.to_numeric(df[column], errors="coerce")
    outside = (value < lower) | (value > upper)
    return outside.fillna(False)


def append_invalid(rows: list[dict], dataset: str, column: str, rule: str, count: int, details: str = "") -> None:
    if count:
        rows.append({
            "dataset": dataset,
            "column": column,
            "rule": rule,
            "invalid_count": int(count),
            "details": details,
        })


def write_categorical_counts(
    frames: Iterable[tuple[str, pd.DataFrame, str]],
    output_path: Path,
) -> None:
    rows: list[dict] = []
    for dataset, df, column in frames:
        counts = df[column].value_counts(dropna=False)
        for value, count in counts.items():
            label = "<MISSING>" if pd.isna(value) else str(value)
            rows.append({
                "dataset": dataset,
                "column": column,
                "value": label,
                "count": int(count),
            })
    pd.DataFrame(rows).to_csv(output_path, index=False)


def audit_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    names = [
        "subscribers.csv",
        "plans.csv",
        "recharges.csv",
        "tickets.csv",
        "policy_eval.csv",
        "few_shot_examples.csv",
    ]
    frames = {name: pd.read_csv(RAW_DIR / name) for name in names}

    summaries: list[dict] = []
    missing_rows: list[dict] = []
    duplicate_rows: list[dict] = []
    for name, df in frames.items():
        summaries.append({
            "dataset": name,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": "; ".join(df.columns),
        })
        for column in df.columns:
            missing_rows.append({
                "dataset": name,
                "column": column,
                "missing_count": int(df[column].isna().sum()),
                "missing_pct": round(float(df[column].isna().mean() * 100), 4),
            })
        duplicate_rows.append({
            "dataset": name,
            "exact_duplicate_rows": int(df.duplicated().sum()),
        })

    pd.DataFrame(summaries).to_csv(OUTPUT_DIR / "dataset_shapes.csv", index=False)
    pd.DataFrame(missing_rows).to_csv(OUTPUT_DIR / "missing_values.csv", index=False)
    pd.DataFrame(duplicate_rows).to_csv(OUTPUT_DIR / "duplicate_summary.csv", index=False)

    subscribers = frames["subscribers.csv"].copy()
    plans = frames["plans.csv"].copy()
    recharges = frames["recharges.csv"].copy()
    tickets = frames["tickets.csv"].copy()
    policy_eval = frames["policy_eval.csv"].copy()
    few_shot = frames["few_shot_examples.csv"].copy()

    invalid_rows: list[dict] = []

    append_invalid(invalid_rows, "subscribers.csv", "age", "outside 10-100 inclusive", int(((pd.to_numeric(subscribers["age"], errors="coerce") < 10) | (pd.to_numeric(subscribers["age"], errors="coerce") > 100)).sum()))
    append_invalid(invalid_rows, "subscribers.csv", "subscriber_id", "missing or blank", int(subscribers["subscriber_id"].isna().sum() + subscribers["subscriber_id"].astype(str).str.strip().eq("").sum()))
    append_invalid(invalid_rows, "subscribers.csv", "subscriber_id", "duplicated identifier", int(subscribers["subscriber_id"].duplicated().sum()))
    append_invalid(invalid_rows, "subscribers.csv", "tenure_months", "outside 0-60 inclusive", int(numeric_outside(subscribers, "tenure_months", 0, 60).sum()))
    append_invalid(invalid_rows, "subscribers.csv", "add_on_count", "outside 0-3 inclusive", int(numeric_outside(subscribers, "add_on_count", 0, 3).sum()))
    append_invalid(invalid_rows, "subscribers.csv", "support_calls_90d", "outside 0-6 inclusive", int(numeric_outside(subscribers, "support_calls_90d", 0, 6).sum()))
    append_invalid(invalid_rows, "subscribers.csv", "channels_watched", "outside 3-30 inclusive", int(numeric_outside(subscribers, "channels_watched", 3, 30).sum()))
    append_invalid(invalid_rows, "subscribers.csv", "churned", "not in {0,1}", int((~subscribers["churned"].isin([0, 1])).sum()))

    for column, lower, upper in [
        ("hours_watched_per_week", 0, 168),
        ("hd_hours_per_week", 0, 168),
        ("sports_hours_per_week", 0, 168),
        ("monthly_recharge_inr", 0, np.inf),
        ("next_cycle_recharge_inr", 0, np.inf),
    ]:
        append_invalid(invalid_rows, "subscribers.csv", column, f"outside {lower}-{upper}", int(numeric_outside(subscribers, column, lower, upper).sum()))

    append_invalid(invalid_rows, "subscribers.csv", "payment_mode", "unexpected value", int((~subscribers["payment_mode"].isin(["UPI", "Card", "NetBanking", "Cash"])).sum() - subscribers["payment_mode"].isna().sum()))
    auto_raw = subscribers["auto_renew"].map(normalize_text).str.casefold()
    append_invalid(invalid_rows, "subscribers.csv", "auto_renew", "not in Yes/No-like values", int((~auto_raw.isin(YES_VALUES | NO_VALUES)).sum()))
    closure_raw = subscribers["closure_request_logged"].map(normalize_text).str.casefold()
    append_invalid(invalid_rows, "subscribers.csv", "closure_request_logged", "not in Yes/No-like values", int((~closure_raw.isin(YES_VALUES | NO_VALUES)).sum()))

    if "plan_id" in subscribers:
        invalid_plan_mask = ~subscribers["plan_id"].isin(plans["plan_id"])
        append_invalid(invalid_rows, "subscribers.csv", "plan_id", "no matching plan", int(invalid_plan_mask.sum()))

    cleaned_duplicate_subscribers = subscribers.drop_duplicates()
    duplicate_subscriber_after_clean = int(cleaned_duplicate_subscribers["subscriber_id"].duplicated().sum())
    append_invalid(invalid_rows, "subscribers.csv", "subscriber_id", "duplicated after exact-row removal", duplicate_subscriber_after_clean)

    invalid_age_mask = (pd.to_numeric(cleaned_duplicate_subscribers["age"], errors="coerce") < 10) | (pd.to_numeric(cleaned_duplicate_subscribers["age"], errors="coerce") > 100)
    append_invalid(invalid_rows, "subscribers.csv", "age", "invalid values after exact-row removal", int(invalid_age_mask.sum()))

    if "plan_id" in plans:
        append_invalid(invalid_rows, "plans.csv", "plan_id", "missing or blank", int(plans["plan_id"].isna().sum() + plans["plan_id"].astype(str).str.strip().eq("").sum()))
        append_invalid(invalid_rows, "plans.csv", "plan_id", "duplicated identifier", int(plans["plan_id"].duplicated().sum()))
    append_invalid(invalid_rows, "plans.csv", "monthly_price_inr", "non-positive", int((pd.to_numeric(plans["monthly_price_inr"], errors="coerce") <= 0).sum()))
    append_invalid(invalid_rows, "plans.csv", "hd_included", "not in {0,1}", int((~plans["hd_included"].isin([0, 1])).sum()))

    recharge_amount = pd.to_numeric(recharges["amount_inr"].astype(str).str.strip().str.replace(r"^INR\s*", "", regex=True), errors="coerce")
    append_invalid(invalid_rows, "recharges.csv", "recharge_id", "duplicated identifier", int(recharges["recharge_id"].duplicated().sum()))
    append_invalid(invalid_rows, "recharges.csv", "subscriber_id", "duplicated identifier before exact-row removal", int(recharges["subscriber_id"].duplicated().sum()))
    append_invalid(invalid_rows, "recharges.csv", "amount_inr", "cannot parse numeric INR amount", int(recharge_amount.isna().sum()))
    append_invalid(invalid_rows, "recharges.csv", "amount_inr", "non-positive", int((recharge_amount <= 0).fillna(False).sum()))
    recharge_status = recharges["status"].map(normalize_category)
    append_invalid(invalid_rows, "recharges.csv", "status", "not success/failed/pending", int((~recharge_status.isin(["success", "failed", "pending"])).sum()))
    recharge_channel = recharges["channel"].map(normalize_category)
    append_invalid(invalid_rows, "recharges.csv", "channel", "not app/web/retail", int((~recharge_channel.isin(["app", "web", "retail"])).sum()))
    recharge_dates = pd.to_datetime(recharges["recharge_date"], errors="coerce")
    append_invalid(invalid_rows, "recharges.csv", "recharge_date", "cannot parse ISO date", int(recharge_dates.isna().sum()))
    invalid_recharge_subscriber = ~recharges["subscriber_id"].isin(subscribers["subscriber_id"])
    append_invalid(invalid_rows, "recharges.csv", "subscriber_id", "no matching subscriber", int(invalid_recharge_subscriber.sum()))

    append_invalid(invalid_rows, "tickets.csv", "ticket_id", "duplicated identifier", int(tickets["ticket_id"].duplicated().sum()))
    append_invalid(invalid_rows, "tickets.csv", "subscriber_id", "no matching subscriber", int((~tickets["subscriber_id"].isin(subscribers["subscriber_id"])).sum()))
    append_invalid(invalid_rows, "tickets.csv", "true_category", "not billing/signal/plan_change/cancellation", int((~tickets["true_category"].isin(["billing", "signal", "plan_change", "cancellation"])).sum()))
    append_invalid(invalid_rows, "tickets.csv", "text", "blank or unreadable ellipsis", int(tickets["text"].isna().sum() + tickets["text"].astype(str).str.strip().isin(["", "..."]).sum()))

    append_invalid(invalid_rows, "few_shot_examples.csv", "text", "missing or blank", int(few_shot["text"].isna().sum() + few_shot["text"].astype(str).str.strip().eq("").sum()))
    append_invalid(invalid_rows, "few_shot_examples.csv", "label", "not billing/signal/plan_change/cancellation", int((~few_shot["label"].isin(["billing", "signal", "plan_change", "cancellation"])).sum()))
    append_invalid(invalid_rows, "few_shot_examples.csv", "text", "duplicated example", int(few_shot["text"].duplicated().sum()))

    append_invalid(invalid_rows, "policy_eval.csv", "question", "missing or blank", int(policy_eval["question"].isna().sum() + policy_eval["question"].astype(str).str.strip().eq("").sum()))
    append_invalid(invalid_rows, "policy_eval.csv", "expected_file", "nonblank value names a missing policy file", int(policy_eval["expected_file"].dropna().map(lambda name: not (PROJECT_ROOT / "data" / "policies" / str(name).strip()).exists()).sum()))

    pd.DataFrame(invalid_rows).to_csv(OUTPUT_DIR / "invalid_values.csv", index=False)

    categorical_frames = [
        ("subscribers.csv", subscribers, "city"),
        ("subscribers.csv", subscribers, "payment_mode"),
        ("subscribers.csv", subscribers, "auto_renew"),
        ("subscribers.csv", subscribers, "closure_request_logged"),
        ("subscribers.csv", subscribers, "churned"),
        ("recharges.csv", recharges, "status"),
        ("recharges.csv", recharges, "channel"),
        ("tickets.csv", tickets, "true_category"),
        ("few_shot_examples.csv", few_shot, "label"),
    ]
    write_categorical_counts(categorical_frames, OUTPUT_DIR / "categorical_values.csv")

    city_normalized = subscribers["city"].map(normalize_city)
    pd.DataFrame(
        [{"city_raw": str(key), "city_canonical": str(normalize_city(key)), "count": int(count)}
         for key, count in subscribers["city"].value_counts().items()]
    ).sort_values(["city_canonical", "city_raw"]).to_csv(OUTPUT_DIR / "city_normalization.csv", index=False)
    pd.DataFrame(
        [{"canonical_city": str(city), "count": int(count)}
         for city, count in city_normalized.value_counts().sort_index().items()]
    ).to_csv(OUTPUT_DIR / "canonical_city_counts.csv", index=False)

    reference_rows = [
        {"relationship": "subscriber.plan_id -> plans.plan_id",
         "source_count": int(len(subscribers)),
         "invalid_count": int((~subscribers["plan_id"].isin(plans["plan_id"])).sum()),
         "invalid_example": "; ".join(sorted(set(subscribers.loc[~subscribers["plan_id"].isin(plans["plan_id"]), "plan_id"].astype(str)))[:10])},
        {"relationship": "recharge.subscriber_id -> subscriber.subscriber_id",
         "source_count": int(len(recharges)),
         "invalid_count": int((~recharges["subscriber_id"].isin(subscribers["subscriber_id"])).sum()),
         "invalid_example": "; ".join(sorted(set(recharges.loc[~recharges["subscriber_id"].isin(subscribers["subscriber_id"]), "subscriber_id"].astype(str)))[:10])},
        {"relationship": "ticket.subscriber_id -> subscriber.subscriber_id",
         "source_count": int(len(tickets)),
         "invalid_count": int((~tickets["subscriber_id"].isin(subscribers["subscriber_id"])).sum()),
         "invalid_example": "; ".join(sorted(set(tickets.loc[~tickets["subscriber_id"].isin(subscribers["subscriber_id"]), "subscriber_id"].astype(str)))[:10])},
    ]
    pd.DataFrame(reference_rows).to_csv(OUTPUT_DIR / "referential_integrity.csv", index=False)

    policy_rows = []
    policy_dir = PROJECT_ROOT / "data" / "policies"
    for policy_path in sorted(policy_dir.glob("*.txt")):
        text = policy_path.read_text(encoding="utf-8")
        policy_rows.append({
            "file": policy_path.name,
            "character_count": len(text),
            "word_count": len(text.split()),
            "missing": int(not text.strip()),
        })
    pd.DataFrame(policy_rows).to_csv(OUTPUT_DIR / "policy_documents.csv", index=False)

    numeric_columns = [
        "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
        "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
        "channels_watched", "support_calls_90d", "next_cycle_recharge_inr",
    ]
    numeric_rows = []
    for column in numeric_columns:
        values = pd.to_numeric(subscribers[column], errors="coerce")
        numeric_rows.append({
            "dataset": "subscribers.csv",
            "column": column,
            "count": int(values.count()),
            "missing": int(values.isna().sum()),
            "min": float(values.min()) if values.count() else np.nan,
            "q1": float(values.quantile(0.25)) if values.count() else np.nan,
            "median": float(values.median()) if values.count() else np.nan,
            "q3": float(values.quantile(0.75)) if values.count() else np.nan,
            "max": float(values.max()) if values.count() else np.nan,
        })
    pd.DataFrame(numeric_rows).to_csv(OUTPUT_DIR / "subscriber_numeric_ranges.csv", index=False)

    write_audit_text(subscribers, cleaned_duplicate_subscribers, recharges, tickets, policy_eval, few_shot)
    return pd.DataFrame(summaries), pd.DataFrame(invalid_rows), pd.DataFrame(reference_rows)


def write_audit_text(
    subscribers: pd.DataFrame,
    subscribers_without_exact_dupes: pd.DataFrame,
    recharges: pd.DataFrame,
    tickets: pd.DataFrame,
    policy_eval: pd.DataFrame,
    few_shot: pd.DataFrame,
) -> None:
    lines = [
        "PART A DATA AUDIT REPORT",
        "========================",
        "",
        "Scope",
        "-----",
        "Audited every CSV under data/raw and every policy text under data/policies.",
        "Raw files were read without modification.",
        "",
        "Subscriber findings",
        "-------------------",
        f"Original records: {len(subscribers)}",
        f"Exact duplicate records: {int(subscribers.duplicated().sum())}",
        f"Records after exact-row removal: {len(subscribers_without_exact_dupes)}",
        f"Duplicate subscriber identifiers after exact-row removal: {int(subscribers_without_exact_dupes['subscriber_id'].duplicated().sum())}",
        f"Missing ages in raw data: {int(subscribers['age'].isna().sum())}",
        f"Invalid ages in raw data (outside 10-100): {int(((pd.to_numeric(subscribers['age'], errors='coerce') < 10) | (pd.to_numeric(subscribers['age'], errors='coerce') > 100)).sum())}",
        f"Missing ages after exact-row removal and invalid-age conversion: {int(pd.to_numeric(subscribers_without_exact_dupes['age'], errors='coerce').apply(lambda value: pd.isna(value) or value < 10 or value > 100).sum())}",
        f"Missing payment modes: {int(subscribers['payment_mode'].isna().sum())}",
        f"Missing next-cycle recharge values: {int(subscribers['next_cycle_recharge_inr'].isna().sum())}",
        "",
        "Cleaning decisions",
        "------------------",
        "- Remove exact duplicate subscriber and recharge rows only.",
        "- Convert age values outside 10-100 to NaN; do not impute.",
        "- Normalize city aliases to seven canonical city names.",
        "- Normalize Yes/No-like values to canonical Yes/No.",
        "- Preserve missing payment_mode and next_cycle_recharge_inr; no arbitrary imputation.",
        "- Normalize recharge status, channel, date and INR amount fields.",
        "- Preserve outliers and unreadable text; they are reported, not silently deleted.",
        "",
        "Dataset findings",
        "----------------",
        f"Plans: {len(pd.read_csv(RAW_DIR / 'plans.csv'))} rows",
        f"Recharges: {len(recharges)} raw rows; exact duplicates={int(recharges.duplicated().sum())}",
        f"Tickets: {len(tickets)} raw rows; ellipsis/unreadable text={int(tickets['text'].astype(str).str.strip().isin(['', '...']).sum())}",
        f"Policy evaluation rows: {len(policy_eval)}; intentional blank expected_file/expected_fact rows={int(policy_eval['expected_file'].isna().sum())}",
        f"Few-shot examples: {len(few_shot)}",
    ]
    (OUTPUT_DIR / "audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    summaries, invalid, references = audit_raw_data()
    print(f"Audited {len(summaries)} datasets; audit outputs written to {OUTPUT_DIR}")
    print(f"Invalid-value rule rows: {len(invalid)}")
    print(references.to_string(index=False))


if __name__ == "__main__":
    main()
