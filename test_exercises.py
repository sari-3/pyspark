"""
test_exercises.py - checks for "PySpark for Data Engineering".

In the Databricks notebook (the setup cell defines check() for you):

    check()                      # check every exercise in exercises.py
    check(4, 5)                  # check only exercises 4 and 5
    check(13, 14, 15, 16)        # the optional Week 4 warm-up exercises
    check(solutions=True)        # instructor: check solutions.py instead

which calls run_checks(spark, scratch_folder, ...). Outside Databricks, the same checks run
from a terminal: python test_exercises.py [4 5] [--solutions]

Each check builds a tiny DataFrame by hand, runs your function on it and compares
the answer with what we expect. Small, hand-made inputs are how data engineers test
transformations: you know the right answer before you run the code.
"""
import importlib
import os
import sys
import traceback
import uuid
from datetime import date

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType

ex = None            # the module under test: exercises or solutions, set by run_checks
SCRATCH = None       # a folder Spark can read and write (a volume on Databricks)


def scratch_dir():
    """A fresh, empty folder under SCRATCH for one check's files."""
    path = os.path.join(SCRATCH, uuid.uuid4().hex[:8])
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def schema(spec):
    """'a:string, b:double' -> StructType. Keeps test data readable."""
    kinds = {"string": StringType(), "double": DoubleType(), "date": DateType()}
    fields = []
    for part in spec.split(","):
        name, kind = [s.strip() for s in part.split(":")]
        fields.append(StructField(name, kinds[kind], True))
    return StructType(fields)


def rows(df, *cols):
    """Collect a DataFrame to a list of plain tuples (optionally only some columns)."""
    if cols:
        df = df.select(*cols)
    return [tuple(r) for r in df.collect()]


def expect(actual, expected, what):
    assert actual == expected, f"{what}\n      expected: {expected!r}\n      got:      {actual!r}"


CLAIM_SPEC = "claim_id:string, policy_id:string, claim_date:date, claim_amount:double, status:string"
POLICY_SPEC = "policy_id:string, customer_id:string, product:string, start_date:date, annual_premium:double, status:string"


# ---------------------------------------------------------------------------
# checks: one function per exercise
# ---------------------------------------------------------------------------
def check_1(spark):
    path = os.path.join(scratch_dir(), "policies.csv")
    with open(path, "w") as f:
        f.write("policy_id,customer_id,product,start_date,end_date,annual_premium,status\n")
        f.write("P1,C1,Motor,2026-01-15,2027-01-14,612.40,ACTIVE\n")
        f.write("P2,C2,Home,2025-03-01,2026-02-28,250.00,LAPSED\n")
    df = ex.read_policies(spark, path)
    types = dict(df.dtypes)
    expect(df.columns, ["policy_id", "customer_id", "product", "start_date", "end_date",
                        "annual_premium", "status"], "column names and order")
    expect(types["start_date"], "date", "start_date type")
    expect(types["end_date"], "date", "end_date type")
    expect(types["annual_premium"], "double", "annual_premium type")
    expect(df.count(), 2, "row count (is the header being read as data?)")
    expect(rows(df.orderBy("policy_id"), "start_date", "annual_premium"),
           [(date(2026, 1, 15), 612.4), (date(2025, 3, 1), 250.0)], "values")


def check_2(spark):
    df = spark.createDataFrame([
        ("P1", "C1", "Motor", date(2026, 1, 1), 600.0, "ACTIVE"),
        ("P2", "C2", "Motor", date(2025, 1, 1), 700.0, "LAPSED"),
        ("P3", "C3", "Home", date(2026, 1, 1), 300.0, "ACTIVE"),
        ("P4", "C4", "Motor", date(2026, 2, 1), 800.0, "ACTIVE"),
    ], schema(POLICY_SPEC))
    out = ex.active_motor_policies(df)
    expect(out.columns, ["policy_id", "customer_id", "annual_premium"], "columns kept")
    expect(sorted(rows(out)), [("P1", "C1", 600.0), ("P4", "C4", 800.0)], "rows kept")


def check_3(spark):
    df = spark.createDataFrame([
        ("P1", "C1", "Motor", date(2026, 1, 1), 1200.0, "ACTIVE"),
        ("P2", "C2", "Home", date(2026, 1, 1), 1000.0, "ACTIVE"),
    ], schema(POLICY_SPEC))
    out = ex.add_monthly_premium(df)
    expect(out.columns, df.columns + ["monthly_premium"], "original columns kept, one added")
    expect(rows(out.orderBy("policy_id"), "monthly_premium"), [(100.0,), (83.33,)], "monthly_premium")


def check_4(spark):
    df = spark.createDataFrame(
        [("CL1", "£1,234.50"), ("CL2", "99.90"), ("CL3", None), ("CL4", "-12.30"), ("CL5", "£1000")],
        schema("claim_id:string, claim_amount:string"))
    out = ex.clean_claim_amount(df)
    expect(dict(out.dtypes)["claim_amount"], "double", "claim_amount type")
    expect(rows(out.orderBy("claim_id"), "claim_amount"),
           [(1234.5,), (99.9,), (None,), (-12.3,), (1000.0,)], "cleaned amounts")


def check_5(spark):
    df = spark.createDataFrame(
        [("CL1", "2026-03-01"), ("CL2", "01/03/2026"), ("CL3", "March 1st"), ("CL4", None), ("CL5", "31/12/2025")],
        schema("claim_id:string, claim_date:string"))
    out = ex.parse_claim_date(df)
    expect(dict(out.dtypes)["claim_date"], "date", "claim_date type")
    expect(rows(out.orderBy("claim_id"), "claim_date"),
           [(date(2026, 3, 1),), (date(2026, 3, 1),), (None,), (None,), (date(2025, 12, 31),)],
           "parsed dates (01/03/2026 is 1 March, UK style)")


def check_6(spark):
    spec = ("customer_id:string, first_name:string, last_name:string, date_of_birth:string, "
            "postcode:string, region:string, signup_date:string")
    df = spark.createDataFrame([
        ("C1", "  amelia ", "SMITH", "1990-01-01", "sw1a 1aa", " london ", "2020-01-01"),
        ("C1", "Amelia", "Smith", "1990-01-01", "SW1A 1AA", "LONDON", "2020-01-01"),
        ("C2", "OLIVER", "o'brien", "1985-05-05", "", "North West", "2021-06-01"),
        ("C2", "OLIVER", "o'brien", "1985-05-05", "", "North West", "2021-06-01"),
    ], schema(spec))
    out = ex.standardise_customers(df)
    expect(out.count(), 2, "row count after removing duplicates (dedupe AFTER standardising?)")
    expect(rows(out.orderBy("customer_id"), "first_name", "last_name", "postcode", "region"),
           [("Amelia", "Smith", "SW1A 1AA", "LONDON"), ("Oliver", "O'brien", None, "NORTH WEST")],
           "standardised values")


def check_7(spark):
    df = spark.createDataFrame([
        ("CL1", "P1", date(2026, 1, 1), 100.0, "SETTLED"),
        ("CL2", None, date(2026, 1, 1), 100.0, "OPEN"),
        ("CL3", "P3", date(2026, 1, 1), None, "OPEN"),
        ("CL4", "P4", date(2026, 1, 1), 0.0, "OPEN"),
        ("CL5", "P5", None, 50.0, "OPEN"),
        ("CL6", None, None, None, "OPEN"),
        ("CL7", "P7", date(2026, 2, 2), 75.5, "SETTLED"),
    ], schema(CLAIM_SPEC))
    valid, rejected = ex.split_valid_claims(df)
    expect(valid.columns, df.columns, "valid has the original columns only")
    expect(sorted(rows(valid, "claim_id")), [("CL1",), ("CL7",)], "valid claims")
    expect(sorted(rows(rejected, "claim_id", "reject_reason")),
           [("CL2", "missing policy_id"), ("CL3", "missing amount"), ("CL4", "non-positive amount"),
            ("CL5", "invalid date"), ("CL6", "missing policy_id")], "rejected claims and reasons")
    expect(valid.count() + rejected.count(), df.count(), "no claim lost or counted twice")


def _claims_and_policies(spark):
    claims = spark.createDataFrame([
        ("CL1", "P1", date(2026, 1, 1), 100.0, "SETTLED"),
        ("CL2", "P2", date(2026, 1, 2), 200.0, "OPEN"),
        ("CL3", "P9", date(2026, 1, 3), 300.0, "OPEN"),
    ], schema(CLAIM_SPEC))
    policies = spark.createDataFrame([
        ("P1", "C1", "Motor", date(2025, 6, 1), 600.0, "ACTIVE"),
        ("P2", "C2", "Home", date(2025, 7, 1), 300.0, "ACTIVE"),
        ("P3", "C3", "Pet", date(2025, 8, 1), 150.0, "ACTIVE"),
    ], schema(POLICY_SPEC))
    return claims, policies


def check_8(spark):
    claims, policies = _claims_and_policies(spark)
    out = ex.enrich_claims(claims, policies)
    expect(out.count(), 3, "every claim kept (including the one with an unknown policy)")
    for c in ["product", "customer_id", "annual_premium"]:
        assert c in out.columns, f"column {c} missing"
    for c in ["start_date"]:
        assert c not in out.columns, f"column {c} should not be carried across from policies"
    expect(sorted(rows(out, "claim_id", "product")), [("CL1", "Motor"), ("CL2", "Home"), ("CL3", None)],
           "product per claim")


def check_9(spark):
    claims, policies = _claims_and_policies(spark)
    out = ex.orphan_claims(claims, policies)
    expect(sorted(out.columns), sorted(claims.columns), "same columns as claims")
    expect(rows(out, "claim_id"), [("CL3",)], "orphan claims")


def check_10(spark):
    df = spark.createDataFrame(
        [("CL1", "Motor", 100.0), ("CL2", "Motor", 200.0), ("CL3", "Home", 50.0), ("CL4", None, 999.0),
         ("CL5", "Pet", 33.333)],
        schema("claim_id:string, product:string, claim_amount:double"))
    out = ex.claims_summary_by_product(df)
    expect(out.columns, ["product", "claim_count", "total_amount", "avg_amount"], "columns")
    expect(rows(out), [("Motor", 2, 300.0, 150.0), ("Home", 1, 50.0, 50.0), ("Pet", 1, 33.33, 33.33)],
           "summary rows, largest total first")


def check_11(spark):
    df = spark.createDataFrame([
        ("CL1", "P1", date(2026, 1, 1), 10.0, "SETTLED"),
        ("CL2", "P1", date(2026, 3, 1), 20.0, "OPEN"),
        ("CL3", "P1", date(2026, 3, 1), 30.0, "OPEN"),
        ("CL4", "P2", date(2025, 5, 5), 40.0, "SETTLED"),
    ], schema(CLAIM_SPEC))
    out = ex.latest_claim_per_policy(df)
    expect(sorted(out.columns), sorted(df.columns), "same columns as the input (helper columns dropped?)")
    expect(sorted(rows(out, "policy_id", "claim_id")), [("P1", "CL3"), ("P2", "CL4")],
           "latest claim per policy")


def check_12(spark):
    customers = spark.createDataFrame(
        [("C1", "LONDON"), ("C2", "LONDON"), ("C3", "WALES")], schema("customer_id:string, region:string"))
    policies = spark.createDataFrame([
        ("P1", "C1", "Motor", date(2026, 1, 1), 500.0, "ACTIVE"),
        ("P2", "C2", "Home", date(2026, 1, 1), 250.5, "ACTIVE"),
        ("P3", "C3", "Pet", date(2026, 1, 1), 900.0, "ACTIVE"),
        ("P4", "C3", "Motor", date(2024, 1, 1), 999.0, "LAPSED"),
    ], schema(POLICY_SPEC))
    out = ex.premium_by_region_sql(spark, customers, policies)
    expect(out.columns, ["region", "policy_count", "total_premium"], "columns")
    expect(rows(out), [("WALES", 1, 900.0), ("LONDON", 2, 750.5)], "rows, largest total first")


def check_challenge(spark):
    policies = spark.createDataFrame([
        ("P1", "C1", "Motor", date(2026, 1, 1), 1000.0, "ACTIVE"),
        ("P2", "C2", "Motor", date(2026, 1, 1), 500.0, "ACTIVE"),
        ("P3", "C3", "Home", date(2026, 1, 1), 400.0, "ACTIVE"),
        ("P4", "C4", "Pet", date(2026, 1, 1), 100.0, "ACTIVE"),
    ], schema(POLICY_SPEC))
    claims = spark.createDataFrame([
        ("CL1", "P1", date(2026, 2, 1), 300.0, "SETTLED"),
        ("CL2", "P1", date(2026, 3, 1), 200.0, "SETTLED"),
        ("CL3", "P1", date(2026, 4, 1), 999.0, "OPEN"),
        ("CL4", "P3", date(2026, 2, 1), 100.0, "SETTLED"),
    ], schema(CLAIM_SPEC))
    out = ex.loss_ratio_by_product(claims, policies)
    expect(out.columns, ["product", "premium", "settled_claims", "loss_ratio"], "columns")
    expect(rows(out), [("Motor", 1500.0, 500.0, 0.333), ("Home", 400.0, 100.0, 0.25), ("Pet", 100.0, 0.0, 0.0)],
           "loss ratios (is Motor premium 1500, not 3500? Check what the join does to premium)")


# ---------------------------------------------------------------------------
# optional: Week 4 warm-up
# ---------------------------------------------------------------------------
def check_13(spark):
    import pyarrow as pa, pyarrow.parquet as pq
    folder = scratch_dir()
    a = [{"event_id": "E1", "claim_id": "C1", "status": "Received"},
         {"event_id": "E2", "claim_id": "C1", "status": "Investigating"},
         {"event_id": "E2", "claim_id": "C1", "status": "Investigating"}]
    b = [{"event_id": "E3", "claim_id": "C2", "status": "Received"},
         {"event_id": "E1", "claim_id": "C1", "status": "Received"}]
    pq.write_table(pa.Table.from_pylist(a), os.path.join(folder, "events_2025.parquet"))
    pq.write_table(pa.Table.from_pylist(b), os.path.join(folder, "events_2026.parquet"))
    out = ex.read_claim_events(spark, folder)
    expect(sorted(rows(out, "event_id")), [("E1",), ("E2",), ("E3",)],
           "events from BOTH files, each exactly once (duplicates can sit in different files)")


def check_14(spark):
    raw = [" received", "INVESTIGATING", "stld", "Agreed ", "?", None, "invstg", "REJECTED", "Paid"]
    df = spark.createDataFrame([(f"E{i}", s) for i, s in enumerate(raw)], schema("event_id:string, status:string"))
    out = ex.standardise_event_status(df)
    expect(out.count(), len(raw), "no rows dropped")
    expect([r[0] for r in rows(out.orderBy("event_id"), "status")],
           ["Received", "Investigating", "Settled", "Agreed", None, None, "Investigating", "Rejected", None],
           "canonical statuses (E0 to E8 in order)")


def check_15(spark):
    from datetime import datetime as dt
    df = spark.createDataFrame([
        ("C1", "Received", dt(2026, 3, 1, 9)), ("C1", "Investigating", dt(2026, 3, 3, 9)),
        ("C1", "Agreed", dt(2026, 3, 8, 21)), ("C1", "Settled", dt(2026, 3, 10, 9)),
        ("C2", "Received", dt(2026, 3, 5, 0)), ("C2", "Investigating", dt(2026, 3, 6, 12)),
        ("C3", "Received", dt(2026, 3, 1, 0)), ("C3", "Rejected", dt(2026, 3, 2, 0)),
        ("C4", "Received", dt(2026, 3, 2, 0)), ("C4", "Investigating", None), ("C4", None, dt(2026, 3, 4, 0)),
    ], "claim_id string, status string, event_ts timestamp")
    out = ex.time_in_status(df, "2026-03-10")
    expect(out.columns, ["claim_id", "status", "entered_at", "left_at", "days_in_status"], "columns")
    expect(sorted(rows(out, "claim_id", "status", "days_in_status")),
           [("C1", "Agreed", 1.5), ("C1", "Investigating", 5.5), ("C1", "Received", 2.0),
            ("C2", "Investigating", 3.5), ("C2", "Received", 1.5),
            ("C3", "Received", 1.0),
            ("C4", "Received", 8.0)],
           "days per status (open statuses run to as_of; Settled and Rejected rows left out)")


def check_16(spark):
    import csv
    df = spark.createDataFrame([("Home", 12.5), ("Motor", 7.25), ("Pet", 3.0)], schema("product:string, avg_days:double"))
    path = os.path.join(scratch_dir(), "output", "summary.csv")
    ex.write_single_csv(df, path)
    assert os.path.isfile(path), f"{path} should be a single file, not a folder (or missing)"
    with open(path) as f:
        got = sorted(tuple(r) for r in csv.reader(f))
    expect(got, sorted([("product", "avg_days"), ("Home", "12.5"), ("Motor", "7.25"), ("Pet", "3.0")]),
           "file contents, with a header row")


CHECKS = [("1", check_1), ("2", check_2), ("3", check_3), ("4", check_4), ("5", check_5), ("6", check_6),
          ("7", check_7), ("8", check_8), ("9", check_9), ("10", check_10), ("11", check_11), ("12", check_12),
          ("challenge", check_challenge)]
OPTIONAL = [("13", check_13), ("14", check_14), ("15", check_15), ("16", check_16)]


def run_checks(spark, scratch, which=(), solutions=False):
    """Run the checks with an existing SparkSession. which: exercise numbers (or 'challenge')."""
    global ex, SCRATCH
    SCRATCH = scratch
    os.makedirs(SCRATCH, exist_ok=True)
    name = "solutions" if solutions else "exercises"
    ex = importlib.reload(importlib.import_module(name))   # always test the latest saved version
    wanted = [str(w) for w in which]
    passed = todo = failed = 0
    print(f"\nChecking {name}.py\n")

    def run(num, fn):
        nonlocal passed, todo, failed
        label = f"Exercise {num}" if num != "challenge" else "Challenge  "
        try:
            fn(spark)
            print(f"  PASS   {label}")
            passed += 1
        except NotImplementedError:
            print(f"  TO DO  {label}")
            todo += 1
        except AssertionError as e:
            print(f"  FAIL   {label}: {e}")
            failed += 1
        except Exception as e:  # a Spark or Python error inside the participant's code
            last = traceback.format_exception_only(type(e), e)[-1].strip().splitlines()[0]
            print(f"  ERROR  {label}: {last[:300]}")
            failed += 1

    for num, fn in CHECKS:
        if not wanted or num in wanted:
            run(num, fn)
    core = (passed, failed, todo)
    if not wanted or any(n in wanted for n, _ in OPTIONAL):
        print("\n  Optional: Week 4 warm-up")
        passed = todo = failed = 0
        for num, fn in OPTIONAL:
            if not wanted or num in wanted:
                run(num, fn)
        opt = (passed, failed, todo)
        print(f"\n{core[0]} passed, {core[1]} failed, {core[2]} still to do"
              f"   |   optional: {opt[0]} passed, {opt[1]} failed, {opt[2]} to try\n")
        return core[1] + opt[1]
    print(f"\n{core[0]} passed, {core[1]} failed, {core[2]} still to do\n")
    return core[1]


def main():
    """Terminal use outside Databricks. --connect runs through Spark Connect, as Databricks does."""
    import tempfile
    from pyspark.sql import SparkSession
    b = SparkSession.builder
    b = b.remote("local[2]") if "--connect" in sys.argv else b.master("local[2]").config("spark.ui.enabled", "false")
    spark = (b.appName("pyspark-course-checks")
             .config("spark.sql.shuffle.partitions", "2")
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    which = [a for a in sys.argv[1:] if not a.startswith("--")]
    failed = run_checks(spark, tempfile.mkdtemp(), which, solutions="--solutions" in sys.argv)
    spark.stop()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
