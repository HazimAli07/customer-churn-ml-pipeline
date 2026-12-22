from unittest import TestCase

import duckdb

from src.retail_retention import cohort


class RetailRetentionTests(TestCase):
    def test_cutoff_separates_feature_and_outcome_windows(self):
        with duckdb.connect() as conn:
            conn.execute("""
                CREATE TABLE purchases (
                    invoice VARCHAR, product VARCHAR, day DATE, customer BIGINT,
                    quantity BIGINT, price DOUBLE
                )
            """)
            conn.execute("""
                INSERT INTO purchases VALUES
                    ('a', 'p', DATE '2011-07-03', 1, 1, 2),
                    ('b', 'p', DATE '2011-09-30', 1, 1, 4),
                    ('c', 'q', DATE '2011-10-01', 1, 1, 100),
                    ('d', 'p', DATE '2011-09-30', 2, 1, 3),
                    ('e', 'q', DATE '2011-11-30', 2, 1, 200),
                    ('f', 'p', DATE '2011-07-02', 3, 1, 2),
                    ('g', 'p', DATE '2011-10-01', 4, 1, 2)
            """)
            result = cohort(conn, "2011-10-01")
        self.assertEqual(result["customer"].tolist(), [1, 2])
        self.assertEqual(result["inactive"].tolist(), [0, 1])
        self.assertEqual(result["spend"].tolist(), [6.0, 3.0])
        self.assertEqual(result["products"].tolist(), [1, 1])
