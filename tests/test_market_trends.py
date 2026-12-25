import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from analysis.market_trends import construction_summary, month_labels, rental_summary, run


def fixture():
    return pd.DataFrame({
        "construction_year": ["۱۳۹۹", "١٣٩٩", "قبل از ۱۳۷۰", "1400", "junk", "1398.5"],
        "cat2_slug": ["residential-rent"] * 5 + ["residential-sell"],
        "created_at_month": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01", "invalid", "2024-01-01"],
        "transformed_rent": ["۱٬۰۰۰", "2000", "3000", "4000", "9000", "10000"],
        "rent_value": [100, 200, 300, 400, 900, 1000],
    })


class MarketTrendTests(unittest.TestCase):
    def test_construction_year_normalization(self):
        counts, info = construction_summary(fixture()["construction_year"])
        self.assertEqual(counts.to_dict("records"), [
            {"construction_year": 1399, "listings": 2}, {"construction_year": 1400, "listings": 1}
        ])
        self.assertEqual(info["excluded_or_unknown"], 3)

    def test_rental_summary_and_cap(self):
        monthly, info = rental_summary(fixture(), 0, 1, 350, 2)
        self.assertEqual(monthly["month"].tolist(), ["2024-01", "2024-02"])
        self.assertEqual(monthly["raw_count"].tolist(), [2, 2])
        self.assertEqual(monthly["filtered_count"].tolist(), [2, 1])
        self.assertEqual(monthly["reportable"].tolist(), [True, False])
        self.assertEqual(monthly.loc[0, "filtered_mean"], 1500)
        self.assertEqual(info["valid_date_and_positive_rent"], 4)

    def test_invalid_quantiles_and_empty_data(self):
        with self.assertRaises(ValueError):
            rental_summary(fixture(), 0.9, 0.1)
        with self.assertRaises(ValueError):
            rental_summary(fixture().iloc[0:0])

    def test_gregorian_labels(self):
        self.assertEqual(month_labels(pd.Series(["2024-01"]), "gregorian"), ["2024-01"])

    def test_end_to_end_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "sample.csv"
            fixture().to_csv(data, index=False)
            out = root / "out"
            report = run(data, out, 0, 1, None, 1, "gregorian")
            self.assertEqual(report["input_rows"], 6)
            self.assertEqual(json.loads((out / "summary.json").read_text())["rent"]["filtered_rows"], 4)
            self.assertEqual(set(p.name for p in out.iterdir()), {
                "summary.json", "rent_trends.csv", "construction_years.csv",
                "rent_trends.png", "construction_years.png"
            })


if __name__ == "__main__":
    unittest.main()
