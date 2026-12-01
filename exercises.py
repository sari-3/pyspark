"""
exercises.py - your work for "PySpark for Data Engineering".

How to work:
  1. Pick the next exercise. Read its docstring: it is the specification.
  2. Delete the `raise NotImplementedError` line and write your code.
  3. Run the checks:   python test_exercises.py      (or: python test_exercises.py 4  for one exercise)
  4. Green PASS? Move on. Red FAIL? Read the message, fix, re-run.

Every exercise takes DataFrames and returns DataFrames. Nothing prints, nothing writes files.
That is what makes each step testable and reusable in the capstone pipeline.

Cheat sheet:  from pyspark.sql import functions as F   ->  F.col, F.lit, F.when, F.round, F.trim ...
"""
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType

# ---------------------------------------------------------------------------
# Module 2: reading data and DataFrame basics
# ---------------------------------------------------------------------------

# Exercise 1 (part a): complete this schema for policies.csv.
# Columns, in file order: policy_id, customer_id, product, start_date, end_date, annual_premium, status
# Dates should be DateType, the premium DoubleType, everything else StringType.
POLICY_SCHEMA = StructType([
    StructField("policy_id", StringType(), nullable=False),
    StructField("customer_id", StringType(), nullable=True ),
    StructField("product", StringType(), nullable=True),
    StructField("start_date", DateType(), nullable=True),
    StructField("end_date", DateType(), nullable=True),
    StructField("annual_premium", DoubleType(), nullable=True),
    StructField("status", StringType(), nullable=True),
])


def read_policies(spark: SparkSession, path: str) -> DataFrame:
    """Exercise 1 (part b): read policies.csv using POLICY_SCHEMA.
    Hint: spark.read.csv(path, header=..., schema=...)"""
    return spark.read.csv(path, header = True, schema = POLICY_SCHEMA)


def active_motor_policies(policies: DataFrame) -> DataFrame:
    """Exercise 2: ACTIVE Motor policies only; keep policy_id, customer_id, annual_premium.
    Hint: combine conditions with & and wrap each one in brackets."""
    return policies.filter((F.col("product") == "Motor") & (F.col("status") == "ACTIVE")).select("policy_id", "customer_id", "annual_premium")


def add_monthly_premium(policies: DataFrame) -> DataFrame:
    """Exercise 3: add monthly_premium = annual_premium / 12, rounded to 2 dp.
    Hint: withColumn and F.round."""
    return policies.withColumn("monthly_premium", F.round(F.col("annual_premium") / 12, 2))


# ---------------------------------------------------------------------------
# Module 3: cleaning and data quality
# ---------------------------------------------------------------------------

def clean_claim_amount(claims: DataFrame) -> DataFrame:
    """Exercise 4: turn text like '£1,234.50' into the number 1234.5 (a double).
    Missing amounts stay null. Negative amounts are kept; Exercise 7 deals with them.
    Hint: F.regexp_replace, then .cast("double")."""
    return claims.withColumn("claim_amount", F.regexp_replace(F.col("claim_amount"), "[£,]", "").try_cast("double"))


def parse_claim_date(claims: DataFrame) -> DataFrame:
    """Exercise 5: claim_date arrives as 'yyyy-MM-dd' or 'dd/MM/yyyy'. Return a real date.
    Anything in neither format becomes null.
    Hint: F.when(...).when(...).otherwise(...), with .rlike() to test the pattern
    and F.to_date(col, format) to convert."""
    return claims.withColumn("claim_date",
        F.when(
            F.col("claim_date").rlike(r"^\d{4}-\d{2}-\d{2}$"),
            F.to_date(F.col("claim_date"), "yyyy-MM-dd")
        ).when(
            F.col("claim_date").rlike(r"^\d{2}/\d{2}/\d{4}$"),
            F.to_date(F.col("claim_date"), "dd/MM/yyyy")
        ).otherwise(None)
    )


def standardise_customers(customers: DataFrame) -> DataFrame:
    """Exercise 6: trim and title-case names, upper-case and trim region and postcode,
    turn empty postcodes into null, then remove exact duplicate rows.
    Hint: F.trim, F.initcap, F.upper, F.when, dropDuplicates."""
    return customers.withColumn("first_name", F.initcap(F.trim(F.col("first_name")))) \
        .withColumn("last_name", F.initcap(F.trim(F.col("last_name")))) \
        .withColumn("postcode", F.when(F.col("postcode") != "", F.upper(F.trim(F.col("postcode")))).otherwise(None)) \
        .withColumn("region", F.upper(F.trim(F.col("region")))) \
        .dropDuplicates(["first_name", "last_name", "postcode", "region"])

    # postcode = F.upper(F.trim("postcode"))
    # return (customers
    #     .withColumn("first_name", F.initcap(F.trim("first_name")))
    #     .withColumn("last_name" , F.initcap(F.trim("last_name")))
    #     .withColumn("region"    , F.upper(F.trim("region")))
    #     .withColumn("postcode"  , F.when(postcode == "", F.lit(None)).otherwise(postcode))
    #     .dropDuplicates()
    # )


def split_valid_claims(claims: DataFrame):
    """Exercise 7: return (valid, rejected). Expects claims already cleaned by Exercises 4 and 5.
    rejected keeps every column plus reject_reason; valid has no reject_reason column.
    Rules are checked in this order, first match wins:
        missing policy_id -> 'missing policy_id'
        missing amount    -> 'missing amount'
        amount <= 0       -> 'non-positive amount'
        missing date      -> 'invalid date'
    Hint: build ONE reject_reason column with a chain of F.when, then filter twice."""
    claims = claims.withColumn("reject_reason",
        F.when(F.col("policy_id").isNull(), "missing policy_id")
        .when(F.col("claim_amount").isNull(), "missing amount")
        .when(F.col("claim_amount") <= 0, "non-positive amount")
        .when(F.col("claim_date").isNull(), "invalid date")
        .otherwise(None)
    )
    valid = claims.filter(F.col("reject_reason").isNull()).drop("reject_reason")
    rejected = claims.filter(F.col("reject_reason").isNotNull())
    return valid, rejected


# ---------------------------------------------------------------------------
# Module 4: joins, aggregations and window functions
# ---------------------------------------------------------------------------

def enrich_claims(claims: DataFrame, policies: DataFrame) -> DataFrame:
    """Exercise 8: add product, customer_id and annual_premium to every claim.
    Keep claims even when the policy is unknown (their new columns are null).
    Hint: select only the policy columns you need before joining. Which join type keeps every claim?"""
    return claims.join(policies.select("policy_id", "product", "customer_id","annual_premium"), "policy_id", "left")


def orphan_claims(claims: DataFrame, policies: DataFrame) -> DataFrame:
    """Exercise 9: claims whose policy_id does not exist in policies (same columns as claims).
    Hint: there is a join type that returns left rows with NO match on the right."""
    return claims.join(policies, "policy_id", "left_anti")


def claims_summary_by_product(enriched: DataFrame) -> DataFrame:
    """Exercise 10: one row per product with claim_count, total_amount and avg_amount
    (both rounded to 2 dp), sorted by total_amount, largest first. Ignore null products.
    Hint: groupBy(...).agg(F.count(...).alias(...), ...)"""
    return enriched.filter(
        F.col("product").isNotNull()
    ).groupBy("product").agg(
        F.count("*").alias("claim_count"),
        F.round(F.sum("claim_amount"), 2).alias("total_amount"),
        F.round(F.avg("claim_amount"), 2).alias("avg_amount")
    ).orderBy(F.col("total_amount").desc())


def latest_claim_per_policy(claims: DataFrame) -> DataFrame:
    """Exercise 11: the most recent claim for each policy (one row per policy_id).
    If two claims share a date, keep the one with the larger claim_id.
    Hint: Window.partitionBy(...).orderBy(...), F.row_number().over(w), keep row 1."""
    w = Window.partitionBy("policy_id").orderBy(F.col("claim_date").desc(), F.col("claim_id").desc())
    return claims.withColumn("row_n", F.row_number().over(w)).filter(F.col("row_n") == 1).drop("row_n")


# ---------------------------------------------------------------------------
# Module 5: Spark SQL
# ---------------------------------------------------------------------------

def premium_by_region_sql(spark: SparkSession, customers: DataFrame, policies: DataFrame) -> DataFrame:
    """Exercise 12: using Spark SQL (not the DataFrame API), for ACTIVE policies return
    region, policy_count and total_premium (rounded to 2 dp), sorted by total_premium desc.
    Expects customers already standardised by Exercise 6.
    Hint: createOrReplaceTempView, then spark.sql(\"\"\" SELECT ... \"\"\")"""
    customers.createOrReplaceTempView("customers")
    policies.createOrReplaceTempView("policies")
    return spark.sql("""
        SELECT
            region,
            COUNT(*) AS policy_count,
            ROUND(SUM(annual_premium), 2) AS total_premium
        FROM policies
        JOIN customers ON policies.customer_id = customers.customer_id
        WHERE status = 'ACTIVE'
        GROUP BY region
        ORDER BY total_premium DESC
    """)


# ---------------------------------------------------------------------------
# Challenge (if you finish early)
# ---------------------------------------------------------------------------

def loss_ratio_by_product(claims: DataFrame, policies: DataFrame) -> DataFrame:
    """Challenge: loss ratio = settled claim amount / premium, per product.
    Return product, premium, settled_claims, loss_ratio (premium and settled_claims to 2 dp,
    loss_ratio to 3 dp), sorted by loss_ratio desc. A product with no settled claims has
    settled_claims 0 and loss_ratio 0.
    Think carefully before you join: what happens to a policy's premium if it has three claims?"""
    premium = policies.groupBy("product").agg(F.sum("annual_premium").alias("premium"))
    settled_claims = claims.filter(
        F.col("status") == "SETTLED"
    ).join(
        policies.select("policy_id", "product"),
        on="policy_id",
        how="inner"
    ).groupBy("product").agg(
        F.sum("claim_amount").alias("settled_claims")
    )
    return premium.join(
        settled_claims,
        on="product",
        how="left"
    ).fillna(
        0, subset=["settled_claims"]
    ).withColumn(
        "loss_ratio",
        F.when(F.col("premium") == 0, 0)
        .otherwise(F.round(F.col("settled_claims") / F.col("premium"), 3))
    ).withColumn(
        "premium", F.round(F.col("premium"), 2)
    ).withColumn(
        "settled_claims", F.round(F.col("settled_claims"), 2)
    ).orderBy(F.col("loss_ratio").desc())



# ---------------------------------------------------------------------------
# Optional: Week 4 warm-up
# These four techniques come up in the Week 4 project. Try them if you finish early,
# or the evening before Week 4. The data is in data/claim_events/: one Parquet file per year,
# one row per status change on a claim (event_id, claim_id, status, event_ts, handler_id).
# ---------------------------------------------------------------------------

CANONICAL_STATUSES = ["Received", "Investigating", "Agreed", "Settled", "Rejected"]
STATUS_ABBREVIATIONS = {"STLD": "Settled", "INVSTG": "Investigating"}
TERMINAL_STATUSES = ["Settled", "Rejected"]


def read_claim_events(spark: SparkSession, folder: str) -> DataFrame:
    """Exercise 13: read EVERY Parquet file in the folder in one call, then remove exact duplicate rows.
    Hint: spark.read.parquet accepts a folder, not just a file."""
    raise NotImplementedError("Exercise 13")


def standardise_event_status(events: DataFrame) -> DataFrame:
    """Exercise 14: map every status to one of CANONICAL_STATUSES.
    Ignore case and surrounding spaces; translate the abbreviations in STATUS_ABBREVIATIONS.
    Anything that still does not match becomes null. Do not drop any rows.
    Hint: tidy with F.upper(F.trim(...)), then F.when chains or F.create_map for the abbreviations,
    F.initcap for the rest, and .isin(CANONICAL_STATUSES) to catch what is left.
    Why map instead of filtering out the odd values? Count what you would lose."""
    raise NotImplementedError("Exercise 14")


def time_in_status(events: DataFrame, as_of: str) -> DataFrame:
    """Exercise 15: how long each claim spent in each status.
    First drop events with a null status or a null event_ts (they cannot be placed in time).
    For each claim, in event_ts order, a status lasts until the claim's NEXT event.
    The claim's last status, if it is not terminal, lasts until as_of ('yyyy-MM-dd').
    Terminal statuses (Settled, Rejected) are not waiting time: leave those rows out.
    Return claim_id, status, entered_at, left_at, days_in_status (rounded to 2 dp).
    Hint: Window.partitionBy("claim_id").orderBy("event_ts"), F.lead("event_ts").over(w),
    F.coalesce(..., F.to_timestamp(F.lit(as_of))), and F.unix_timestamp for the difference in seconds."""
    raise NotImplementedError("Exercise 15")


def write_single_csv(df: DataFrame, path: str) -> None:
    """Exercise 16: write df to exactly ONE CSV file at path (a file, not a folder), with a header.
    Spark normally writes a folder of part files: write any DataFrame with df.write.csv(...) to your
    volume and look at what appears in Catalog Explorer.
    Hint: df.coalesce(1) writes one part file into a folder (put it next to path, e.g. path + "_parts");
    then find it with glob and move it with shutil. Volumes behave like ordinary folders for os, glob and shutil.
    (For a small summary, df.toPandas().to_csv(path, index=False) also works. Why only for small ones?)"""
    raise NotImplementedError("Exercise 16")
