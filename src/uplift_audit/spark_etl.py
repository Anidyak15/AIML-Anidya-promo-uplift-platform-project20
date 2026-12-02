from pathlib import Path


def run_spark_impression_etl(
    exposures_csv: str | Path,
    redemptions_csv: str | Path,
    eligibility_csv: str | Path,
    output_parquet: str | Path,
) -> dict:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder.appName("PromoUpliftETL")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    try:
        exp_df = spark.read.csv(str(exposures_csv), header=True, inferSchema=True)
        red_df = spark.read.csv(str(redemptions_csv), header=True, inferSchema=True)
        elg_df = spark.read.csv(str(eligibility_csv), header=True, inferSchema=True)

        joined = (
            exp_df.join(elg_df.filter(F.col("is_eligible") == True), on="user_id", how="inner")
            .join(red_df, on="user_id", how="left")
            .fillna({"redeemed": 0, "spend": 0.0})
        )

        catalyst_plan = joined._jdf.queryExecution().toString()

        seg_agg = joined.groupBy("segment", "treated").agg(
            F.count("user_id").alias("impressions"),
            F.sum("redeemed").alias("conversions"),
            F.avg("spend").alias("avg_spend"),
        )

        rdd_variant_counts = (
            exp_df.rdd.map(lambda row: (row["variant"], 1))
            .reduceByKey(lambda a, b: a + b)
            .collect()
        )

        out = Path(output_parquet)
        out.parent.mkdir(parents=True, exist_ok=True)
        joined.write.mode("overwrite").parquet(str(out))

        return {
            "summary_df": seg_agg.toPandas(),
            "rdd_variant_counts": dict(rdd_variant_counts),
            "catalyst_plan": catalyst_plan,
            "parquet_path": str(out),
        }
    finally:
        spark.stop()
