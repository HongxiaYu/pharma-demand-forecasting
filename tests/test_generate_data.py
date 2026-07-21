import unittest

from src.generate_data import build_dataset, expected_columns, validate_dataset


class GenerateDataTests(unittest.TestCase):
    def test_dataset_has_multiple_medicines_and_valid_schema(self):
        df = build_dataset(start_date="2022-01-01", end_date="2022-01-31")

        self.assertTrue(set(expected_columns).issubset(df.columns))
        self.assertGreaterEqual(df["medicine"].nunique(), 2)
        self.assertTrue((df["sales"] >= 0).all())
        self.assertTrue((df["holiday"].isin([0, 1])).all())
        self.assertTrue((df["promotion"].isin([0, 1])).all())
        self.assertTrue((df["stockout"].isin([0, 1])).all())
        self.assertEqual(validate_dataset(df), [])


if __name__ == "__main__":
    unittest.main()
