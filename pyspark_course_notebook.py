# Databricks notebook source
# MAGIC %md
# MAGIC # PySpark for Data Engineering
# MAGIC **Digital Futures | Engineering Tomorrow. Together.**
# MAGIC
# MAGIC Your workspace for the day, on Databricks Free Edition. Your exercises live in `exercises.py`, in this same folder:
# MAGIC open it from the workspace browser on the left. Changes save automatically.
# MAGIC
# MAGIC **Free Edition has a daily usage limit.** Run a cell once, read the result, and re-run only the cell you changed.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup (run once)
# MAGIC Before running this cell:
# MAGIC 1. In **Catalog**, open `workspace` > `default`, choose **Create** > **Volume**, and name it `pyspark_course`.
# MAGIC 2. Check this notebook is connected to **Serverless** (top right).

# COMMAND ----------

CATALOG, SCHEMA, VOLUME = "workspace", "default", "pyspark_course"
BASE = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
DATA, LAKE, OUTPUT, SCRATCH = f"{BASE}/data", f"{BASE}/lake", f"{BASE}/output", f"{BASE}/scratch"

import os
if not os.path.exists(BASE):
    raise RuntimeError(f"Volume not found: {BASE}. In Catalog open workspace > default, "
                       f"choose Create > Volume and name it {VOLUME}.")

from pyspark.sql import Window
from pyspark.sql import functions as F
spark.conf.set("spark.sql.session.timeZone", "UTC")

import generate_data, test_exercises
if not os.path.exists(f"{DATA}/claims.jsonl"):
    generate_data.main(out=DATA)          # writes the Meridian dataset into your volume

def check(*which, solutions=False):
    """Run the checks: check() for all, check(4, 5) for some."""
    test_exercises.run_checks(spark, SCRATCH, which, solutions)

print("Ready. Spark", spark.version, "| data in", DATA)

# COMMAND ----------

check() # all exercises
check(4, 5) # only exercises 4 and 5


# COMMAND ----------

# MAGIC %md
# MAGIC ## Your scoreboard
# MAGIC Run this whenever you want to check your work. Pass exercise numbers to check only some, for example `check(4, 5)`.

# COMMAND ----------

check()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 1: Why Spark
# MAGIC Transformations build a plan. Actions run it. Predict which lines do real work before you run them.

# COMMAND ----------

df = spark.range(10_000_000)               # instant: nothing has run yet
evens = df.filter(F.col("id") % 2 == 0)    # still instant: just a plan
evens.explain()                            # the plan Spark has built
evens.count()                              # an action: now the work happens

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 2: Reading data and DataFrame basics

# COMMAND ----------

raw = spark.read.csv(f"{DATA}/policies.csv", header=True)
raw.printSchema()          # every column is a string

inferred = spark.read.csv(f"{DATA}/policies.csv", header=True, inferSchema=True)
inferred.printSchema()     # types guessed, at the cost of reading the file twice

# COMMAND ----------

claims = spark.read.json(f"{DATA}/claims.jsonl")
claims.show(5, truncate=False)   # what looks wrong?

# COMMAND ----------

(inferred
    .select("policy_id", "product", "annual_premium")
    .filter(F.col("product") == "Home")
    .show(3))

# COMMAND ----------

# MAGIC %md
# MAGIC Now complete **Exercises 1 to 3** in `exercises.py`, then check them.

# COMMAND ----------

check(1,2,3)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 3: Cleaning and data quality
# MAGIC Profile before you clean.

# COMMAND ----------

# null count per column
claims.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in claims.columns]).show()

# COMMAND ----------

customers = spark.read.csv(f"{DATA}/customers.csv", header=True)
customers.groupBy("region").count().orderBy("region").show(40)   # how many regions are there really?

# COMMAND ----------

# which amounts are not plain numbers?
claims.filter(~F.col("claim_amount").rlike(r"^-?[0-9.]+$")).select("claim_amount").show(5)

# Databricks runs in ANSI mode: casting text that is not a number raises an error.
# try_cast returns null instead. Uncomment one line at a time and compare:
# claims.select(F.col("claim_amount").cast("double")).show(5)
claims.select(F.col("claim_amount").try_cast("double")).show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC Now complete **Exercises 4 to 7**.

# COMMAND ----------

check(4, 5, 6, 7)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 4: Joins, aggregations and windows

# COMMAND ----------

policies = inferred
j = claims.join(policies.select("policy_id", "product"), "policy_id", "left")
j.groupBy("product").count().show()     # why is there a NULL product? used left join

# COMMAND ----------

w = Window.partitionBy("product").orderBy(F.col("annual_premium").desc())
policies.withColumn("rank", F.row_number().over(w)).filter("rank <= 2").show()

# COMMAND ----------

# MAGIC %md
# MAGIC Now complete **Exercises 8 to 11**.

# COMMAND ----------

check(8, 9, 10, 11)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 5: Spark SQL and writing data

# COMMAND ----------

policies.createOrReplaceTempView("policies")
spark.sql('''
    SELECT product, COUNT(*) AS n, ROUND(AVG(annual_premium), 2) AS avg_premium
    FROM policies GROUP BY product
''').show()

# COMMAND ----------

# policies.write.mode("overwrite").partitionBy("product").parquet(f"{LAKE}/demo_policies")
# print(sorted(os.listdir(f"{LAKE}/demo_policies")))        # also visible in Catalog Explorer
spark.read.parquet(f"{LAKE}/demo_policies").filter("product = 'Pet'").explain()   # look for PartitionFilters

# COMMAND ----------

# MAGIC %md
# MAGIC Now complete **Exercise 12**.

# COMMAND ----------

check(12)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 6: Performance and production
# MAGIC A bigger dataset makes the plans more interesting (about a minute to generate, once).

# COMMAND ----------

BIG = f"{BASE}/data_big"
if not os.path.exists(f"{BIG}/claims.jsonl"):
    generate_data.main(scale=50, out=BIG)
big = spark.read.json(f"{BIG}/claims.jsonl")
pol = spark.read.csv(f"{BIG}/policies.csv", header=True, inferSchema=True)


# COMMAND ----------

# A join hint asks Spark to treat policies as big: a sort-merge join. Each Exchange is a shuffle.
big.join(pol.hint("merge"), "policy_id").groupBy("product").count().explain()

# COMMAND ----------

# Broadcast: the small table is copied to every executor, so the big one is not shuffled
big.join(F.broadcast(pol.select("policy_id", "product")), "policy_id").explain()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Module 7: Capstone
# MAGIC Complete the TODOs in `pipeline.py`, then run it.

# COMMAND ----------

import importlib, pipeline
importlib.reload(pipeline)
pipeline.run(spark, DATA, LAKE)                   # uses your functions from exercises.py
# pipeline.run(spark, DATA, LAKE, solutions=True) # only if your trainer has given you solutions.py

# COMMAND ----------

# Prove that no claim was lost
bronze = spark.read.parquet(f"{LAKE}/bronze/claims").count()
silver = spark.read.parquet(f"{LAKE}/silver/claims").count()
quarantine = spark.read.parquet(f"{LAKE}/silver/quarantine")
print(f"bronze {bronze} = silver {silver} + quarantine {quarantine.count()}?", bronze == silver + quarantine.count())
quarantine.groupBy("reject_reason").count().orderBy(F.col("count").desc()).show()

# COMMAND ----------

spark.read.parquet(f"{LAKE}/gold/claims_by_product").show()
spark.read.parquet(f"{LAKE}/gold/premium_by_region").show()
spark.read.parquet(f"{LAKE}/gold/loss_ratio_by_product").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Challenge
# MAGIC Write `loss_ratio_by_product` in `exercises.py`, check it, then add it to gold in `pipeline.py`.

# COMMAND ----------

check("challenge")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional: Week 4 warm-up
# MAGIC Four techniques you will need in the Week 4 project. Try them if you finish early, or the evening before Week 4.
# MAGIC
# MAGIC `claim_events/` in your data folder holds one Parquet file per year. Each row is one status change on one claim:
# MAGIC `event_id`, `claim_id`, `status`, `event_ts`, `handler_id`. Look at it first: what is wrong?

# COMMAND ----------

raw_events = spark.read.parquet(f"{DATA}/claim_events")     # a folder: every file in it is read
print(raw_events.count(), "rows")
raw_events.groupBy("status").count().orderBy("count").show(30)

# COMMAND ----------

# MAGIC %md
# MAGIC Now complete **Exercises 13 to 16** in `exercises.py`.

# COMMAND ----------

check(13, 14, 15, 16)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Put them together: how long do claims wait in each status?
# MAGIC This uses your functions, so finish 13 to 16 first.

# COMMAND ----------

import importlib, exercises
importlib.reload(exercises)                       # pick up your latest changes

events = exercises.read_claim_events(spark, f"{DATA}/claim_events")
events = exercises.standardise_event_status(events)
durations = exercises.time_in_status(events, "2026-11-20")

claims_ = spark.read.json(f"{DATA}/claims.jsonl").select("claim_id", "policy_id")
products = spark.read.csv(f"{DATA}/policies.csv", header=True).select("policy_id", "product")

summary = (durations
    .join(claims_, "claim_id", "left")
    .join(products, "policy_id", "left")
    .groupBy("product", "status")
    .agg(F.count("*").alias("n"),
         F.round(F.avg("days_in_status"), 1).alias("avg_days"),
         F.round(F.percentile_approx("days_in_status", 0.5), 1).alias("median_days"),
         F.round(F.max("days_in_status"), 0).alias("max_days"))
    .orderBy("product", "status"))
summary.show(20)

exercises.write_single_csv(summary, f"{OUTPUT}/status_durations.csv")
print(open(f"{OUTPUT}/status_durations.csv").read()[:400])

# COMMAND ----------

# MAGIC %md
# MAGIC Now download `status_durations.csv`: in **Catalog**, open `workspace` > `default` > `pyspark_course` > `output`,
# MAGIC select the file and choose **Download**. You will do exactly this in Week 4.
# MAGIC
# MAGIC **Investigate before you report.** Which product and status look slowest? Now look at `max_days`.
# MAGIC Some claims seem to have waited years. Find them, look at their raw events, and decide:
# MAGIC is this a business problem or a data problem? What would you do about it, and how would you explain it to the head of claims?

# COMMAND ----------

durations.orderBy(F.col("days_in_status").desc()).show(5)
# pick one claim_id from above and look at everything we know about it:
# raw_events.filter(F.col("claim_id") == "CL0000000").orderBy("event_ts").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Before you leave
# MAGIC Your work stays in your Free Edition workspace. To keep a copy, right-click the `pyspark_course` folder and choose **Download as** > **Source File**.