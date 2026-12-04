import unittest
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PartATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ROOT / "data" / "raw"
        cls.clean = ROOT / "data" / "clean"
        cls.sub_raw = pd.read_csv(cls.raw / "subscribers.csv")
        cls.sub = pd.read_csv(cls.clean / "subscribers.csv")
        cls.plans = pd.read_csv(cls.clean / "plans.csv")
        cls.recharges = pd.read_csv(cls.clean / "recharges.csv")
        cls.tickets = pd.read_csv(cls.clean / "tickets.csv")

    def test_subscriber_clean_shape_and_duplicates(self):
        self.assertEqual(len(self.sub_raw), 2415)
        self.assertEqual(len(self.sub), 2400)
        self.assertEqual(self.sub.duplicated().sum(), 0)
        self.assertEqual(self.sub["subscriber_id"].duplicated().sum(), 0)

    def test_subscriber_age_and_missing_values(self):
        age = pd.to_numeric(self.sub["age"], errors="coerce")
        self.assertEqual(int(((age < 10) | (age > 100)).sum()), 0)
        self.assertEqual(int(age.isna().sum()), 104)

    def test_city_canonicalization(self):
        expected = {"Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Pune"}
        self.assertEqual(set(self.sub["city"].dropna().unique()), expected)

    def test_referential_integrity(self):
        self.assertEqual(int((~self.sub["plan_id"].isin(self.plans["plan_id"])).sum()), 0)
        recharges_invalid = int((~self.recharges["subscriber_id"].isin(self.sub["subscriber_id"])).sum())
        self.assertEqual(recharges_invalid, 0)
        self.assertEqual(int((~self.tickets["subscriber_id"].isin(self.sub["subscriber_id"])).sum()), 0)

    def test_recharge_cleaning(self):
        self.assertEqual(len(self.recharges), 12985)
        self.assertEqual(self.recharges.duplicated().sum(), 0)
        self.assertEqual(set(self.recharges["status"].dropna().unique()), {"success", "failed", "pending"})
        self.assertEqual(set(self.recharges["channel"].dropna().unique()), {"app", "web", "retail"})

    def test_target_validity(self):
        self.assertEqual(set(self.sub["churned"].dropna().unique()), {0, 1})


if __name__ == "__main__":
    unittest.main()
