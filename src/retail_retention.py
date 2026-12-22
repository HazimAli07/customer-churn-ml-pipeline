"""Evaluate 60-day purchase inactivity from the official UCI Online Retail II workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
ARCHIVE = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WINDOWS = {
    "train": ("2010-06-01", "2010-08-01", "2010-10-01", "2010-12-01"),
    "validation": ("2011-04-01",),
    "test": ("2011-10-01",),
}
LOOKBACK = 90
HORIZON = 60
RATES = (5, 10, 15, 25, 40)
NUMERIC_FEATURES = ("recency", "orders", "spend", "products", "observed_tenure", "order_days")


def import_workbook(conn, path):
    accum = []
    with ZipFile(path) as archive, archive.open("online_retail_II.xlsx") as workbook:
        with pd.ExcelFile(workbook, engine="calamine") as source:
            for sheet in source.sheet_names:
                columns = {"Invoice": "invoice", "StockCode": "product", "InvoiceDate": "purchased",
                           "Customer ID": "customer", "Quantity": "quantity", "Price": "price"}
                data = source.parse(sheet, usecols=list(columns)).rename(columns=columns)
                data["purchased"] = pd.to_datetime(data["purchased"], errors="raise")
                data = data.astype({"invoice": "string", "product": "string"})
                conn.register("sheet_rows", data)
                names = ["invoice::VARCHAR AS invoice", "product::VARCHAR AS product", "purchased::TIMESTAMP AS purchased",
                         "customer::BIGINT AS customer", "quantity::BIGINT AS quantity", "price::DOUBLE AS price"]
                if not accum:
                    conn.execute("CREATE TABLE raw AS SELECT " + ", ".join(names) + " FROM sheet_rows")
                else:
                    conn.execute("INSERT INTO raw SELECT " + ", ".join(names) + " FROM sheet_rows")
                conn.unregister("sheet_rows")
                accum.append({"sheet": sheet, "rows": len(data)})
    return accum


def prepare(conn):
    raw, unidentified, unqualified = conn.execute("""
        SELECT count(*), count(*) FILTER (WHERE customer IS NULL),
            count(*) FILTER (WHERE customer IS NOT NULL AND NOT COALESCE(
                purchased IS NOT NULL AND invoice <> '' AND product <> '' AND
                NOT starts_with(upper(invoice), 'C') AND quantity > 0 AND price > 0, false
            ))
        FROM raw
    """).fetchone()
    if raw != 1067371:
        raise ValueError(f"Expected UCI's 1,067,371 source rows, found {raw:,}")
    conn.execute("""
        CREATE TABLE purchases AS SELECT DISTINCT invoice, product, purchased::DATE AS day,
                    purchased, customer, quantity, price
        FROM raw WHERE customer IS NOT NULL AND purchased IS NOT NULL AND invoice <> '' AND product <> ''
          AND NOT starts_with(upper(invoice), 'C') AND quantity > 0 AND price > 0
    """)
    used, customers, first, last = conn.execute("""
        SELECT count(*), count(DISTINCT customer), min(day), max(day) FROM purchases
    """).fetchone()
    return {"sourceRows": raw, "missingCustomerRows": unidentified, "otherExcludedRows": unqualified,
            "duplicateRows": raw - unidentified - unqualified - used, "eligiblePurchaseLines": used,
            "identifiedCustomers": customers, "firstPurchaseDate": str(first), "lastPurchaseDate": str(last)}


def cohort(conn, cutoff):
    return conn.execute(f"""
        WITH settings AS (SELECT ?::DATE AS cutoff),
        recent AS (
            SELECT customer, date_diff('day', max(day), cutoff) AS recency, count(DISTINCT invoice) AS orders,
                   sum(quantity * price) AS spend, count(DISTINCT product) AS products,
                   count(DISTINCT day) AS order_days
            FROM purchases, settings WHERE day >= cutoff - {LOOKBACK} AND day < cutoff
            GROUP BY customer, cutoff
        ), history AS (
            SELECT customer, date_diff('day', min(day), cutoff) AS observed_tenure
            FROM purchases, settings WHERE day < cutoff GROUP BY customer, cutoff
        ), returns AS (
            SELECT DISTINCT customer FROM purchases, settings WHERE day >= cutoff AND day < cutoff + {HORIZON}
        )
        SELECT recent.*, history.observed_tenure,
               (returns.customer IS NULL)::INT AS inactive, hash(recent.customer) AS stable_order
        FROM recent JOIN history USING (customer) LEFT JOIN returns USING (customer)
        ORDER BY recent.customer
    """, [cutoff]).fetchdf()


def features(rows):
    return np.log1p(rows.loc[:, list(NUMERIC_FEATURES)].to_numpy())


def evaluate(rows, scores):
    inactive = rows["inactive"].to_numpy() == 1
    baseline = rows["recency"].to_numpy()
    result = {"eligible": len(rows), "inactive": int(inactive.sum()), "ranking": {}}
    for key, score in (("model", scores), ("baseline", baseline)):
        ranked = np.lexsort((rows["stable_order"].to_numpy(), -score))
        workload = []
        for rate in RATES:
            queue = int(np.ceil(rate * len(rows) / 100))
            hits = int(inactive[ranked[:queue]].sum())
            workload.append({"rate": rate, "contacted": queue, "inactiveContacted": hits})
        result["ranking"][key] = {
            "averagePrecision": float(average_precision_score(inactive, score)),
            "rocAuc": float(roc_auc_score(inactive, score)), "workload": workload,
        }
    return result


def run(path):
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as conn:
        sheets = import_workbook(conn, path)
        quality = prepare(conn)
        windows = {split: [cohort(conn, day) for day in dates] for split, dates in WINDOWS.items()}
    training = pd.concat(windows["train"], ignore_index=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(features(training), training["inactive"].to_numpy())
    result = {
        "source": SOURCE, "archive": ARCHIVE, "worksheets": sheets, "quality": quality,
        "lookbackDays": LOOKBACK, "outcomeDays": HORIZON, "cutoffs": WINDOWS,
        "features": NUMERIC_FEATURES, "rates": RATES, "trainCohortRows": len(training),
        "trainUniqueCustomers": int(training["customer"].nunique()),
        "evaluations": {},
    }
    with path.open("rb") as stream:
        result["archiveSha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for split in ("validation", "test"):
        rows = windows[split][0]
        scores = model.predict_proba(features(rows))[:, 1]
        result["evaluations"][split] = evaluate(rows, scores)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/retail.json"))
    args = parser.parse_args()
    result = run(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({key: result[key] for key in ("quality", "evaluations")})


if __name__ == "__main__":
    main()
