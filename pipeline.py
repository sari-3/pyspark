"""
pipeline.py - the capstone: a bronze -> silver -> gold pipeline for Meridian Insurance.

In the Databricks notebook:
    pipeline.run(spark, DATA, LAKE)                    # uses YOUR functions from exercises.py
    pipeline.run(spark, DATA, LAKE, solutions=True)    # uses the model functions, if yours are not finished

Reads DATA, writes Parquet to LAKE:
    lake/bronze/...   raw data as received, plus _ingested_at and _source_file
    lake/silver/...   cleaned and typed; bad claims in silver/quarantine with a reject_reason
    lake/gold/...     business tables that answer a question

Your tasks are marked TODO. Bronze and the writing code are done for you.
"""
import importlib
import os
import sys
import exercises

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

T = exercises  # your functions from exercises.   # the transformations: exercises or solutions, chosen by run()


def add_ingest_metadata(df):
    """Bronze adds lineage: when each row arrived and which file it came from."""
    return (df.withColumn("_ingested_at", F.current_timestamp())
              .withColumn("_source_file", F.col("_metadata.file_path")))


def bronze(spark, input_dir):
    """DONE: read each source as it arrives and add lineage columns."""
    return {
        "customers": add_ingest_metadata(spark.read.csv(os.path.join(input_dir, "customers.csv"), header=True)),
        "policies": add_ingest_metadata(T.read_policies(spark, os.path.join(input_dir, "policies.csv"))),
        "claims": add_ingest_metadata(spark.read.json(os.path.join(input_dir, "claims.jsonl"))),
    }


def silver(b):
    """Clean every table. Return a dict with customers, policies, claims and quarantine."""
    meta = ["_ingested_at", "_source_file"]
    policies = b["policies"].drop(*meta)

    # TODO 1: customers = the bronze customers, without the meta columns, standardised (Exercise 6)
    customers = T.standardise_customers(b["customers"].drop(*meta))

    # TODO 2: claims = the bronze claims, without meta columns, with amount cleaned (Ex 4) and date parsed (Ex 5)
    claims = T.clean_claim_amount(b["claims"].drop(*meta))
    claims = T.parse_claim_date(claims)

    # TODO 3: split claims into valid and rejected (Exercise 7)
    valid, rejected = T.split_valid_claims(claims)

    # TODO 4: claims for unknown policies are also bad data.
    #   a) find orphans among the VALID claims (Exercise 9) and give them reject_reason 'unknown policy'
    orphans = T.orphan_claims(valid, policies).withColumn("reject_reason", F.lit("unknown policy"))
    #   b) remove those orphans from valid (hint: a left_anti join on claim_id)
    valid = valid.join(orphans.select("claim_id"), "claim_id", "left_anti")
    #   c) quarantine = rejected and orphans together (hint: unionByName)
    quarantine = rejected.unionByName(orphans)

    return {"customers": customers, "policies": policies, "claims": valid, "quarantine": quarantine}


def gold(s, spark):
    """Build the business tables. Return a dict of name -> DataFrame."""
    # TODO 5: claims_by_product = enrich the silver claims (Ex 8), then summarise them (Ex 10)
    enriched = T.enrich_claims(s["claims"], s["policies"])
    claims_by_product = T.claims_summary_by_product(enriched)
    # TODO 6: premium_by_region = Exercise 12 on the silver customers and policies
    premium_by_region = T.premium_by_region_sql(spark, s["customers"], s["policies"])
    # STRETCH: loss_ratio_by_product = the Challenge function
    loss_ratio_by_product = T.loss_ratio_by_product(s["claims"], s["policies"])
    return {"claims_by_product": claims_by_product,
        "premium_by_region": premium_by_region,
        "loss_ratio_by_product": loss_ratio_by_product}


def write(tables, layer, output_dir, partition_by=None):
    """DONE: write each DataFrame as Parquet, optionally partitioned by a column."""
    for name, df in tables.items():
        if df is None:
            print(f"  skipped {layer}/{name} (still a TODO)")
            continue
        path = os.path.join(output_dir, layer, name)
        w = df.write.mode("overwrite")
        if partition_by and name in partition_by:
            w = w.partitionBy(partition_by[name])
        w.parquet(path)
        print(f"  wrote {layer}/{name:<24} {df.sparkSession.read.parquet(path).count():>6} rows")


def run(spark, input_dir, output_dir, solutions=False):
    """Run bronze, silver and gold. Re-imports your functions so the latest saved version is used."""
    global T
    T = importlib.reload(importlib.import_module("solutions" if solutions else "exercises"))
    b = bronze(spark, input_dir)
    write(b, "bronze", output_dir)
    s = silver(b)
    write(s, "silver", output_dir, partition_by={"policies": "product"})
    g = gold(s, spark)
    write(g, "gold", output_dir)
    print("\nDone. Check: silver claims + quarantine should add up to bronze claims.")


if __name__ == "__main__":   # outside Databricks: python pipeline.py [--solutions]
    spark = SparkSession.builder.master("local[*]").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    run(spark, "data", "lake", solutions="--solutions" in sys.argv)
