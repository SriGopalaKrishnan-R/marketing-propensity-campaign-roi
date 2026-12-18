"""Local PySpark and HiveQL ETL pipeline for Project 03: Marketing Propensity."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _configure_java_and_python() -> None:
    """Ensure JAVA_HOME and PySpark Python executables are configured on Windows."""
    if not os.environ.get("JAVA_HOME"):
        default_jdk = Path(r"C:\Program Files\Microsoft\jdk-17.0.21.103-hotspot")
        if default_jdk.exists():
            os.environ["JAVA_HOME"] = str(default_jdk)
            os.environ["PATH"] = f"{default_jdk / 'bin'};{os.environ.get('PATH', '')}"
    os.environ["PYSPARK_PYTHON"] = "python"
    os.environ["PYSPARK_DRIVER_PYTHON"] = "python"


def main() -> None:
    _configure_java_and_python()
    from pyspark.sql import SparkSession

    proj_dir = Path(__file__).resolve().parent.parent
    local_data = proj_dir / "data" / "bank.csv"
    data_path = local_data if local_data.exists() else proj_dir.parent / "data" / "bank.csv"
    out_dir = proj_dir / "outputs"
    out_dir.mkdir(exist_ok=True)

    builder = (
        SparkSession.builder
        .appName("CFR_Marketing_Spark_Hive_ETL")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
    )
    if os.environ.get("HADOOP_HOME"):
        builder = builder.config("spark.sql.warehouse.dir", (out_dir / "spark_warehouse").as_uri()).enableHiveSupport()

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    try:
        df = spark.read.csv(str(data_path), header=True, inferSchema=True)
        if os.environ.get("HADOOP_HOME"):
            spark.sql("CREATE DATABASE IF NOT EXISTS cfr_marketing_db")
            spark.sql("USE cfr_marketing_db")
        df.createOrReplaceTempView("marketing_campaigns_raw")

        summary_df = spark.sql("""
            SELECT
                CASE
                    WHEN euribor3m < 2.0 THEN 'Low Rate (<2%)'
                    WHEN euribor3m < 4.5 THEN 'Mid Rate (2-4.5%)'
                    ELSE 'High Rate (>=4.5%)'
                END AS rate_regime,
                poutcome AS prior_outcome,
                COUNT(*) AS prospects,
                SUM(y) AS conversions,
                ROUND(100.0 * AVG(y), 2) AS conversion_rate_pct,
                ROUND(SUM(y * 180.0 - 12.0), 2) AS realized_net_margin_usd
            FROM marketing_campaigns_raw
            GROUP BY 1, 2
            ORDER BY rate_regime, conversion_rate_pct DESC
        """)
        summary_pd = summary_df.toPandas()
        summary_pd.to_csv(out_dir / "spark_hive_macro_summary.csv", index=False)
        print("Spark + Hive Macro Regime x Prior Outcome Summary:")
        print(summary_pd.to_string(index=False))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
