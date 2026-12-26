import os
import pyspark
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, udf
from pyspark.sql.types import StructType, StructField, DoubleType, LongType, StringType
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

# Automatically select the Kafka connector package for the PySpark version
spark_version = pyspark.__version__
scala_version = "2.13" if spark_version.startswith("4.") else "2.12"
kafka_package = f"org.apache.spark:spark-sql-kafka-0-10_{scala_version}:{spark_version}"

print(f"Selected Spark Package: {kafka_package}")

# 1. Start the Spark session (Spark UI opens at localhost:4040)
spark = SparkSession.builder \
    .appName("LoLRealTimeStreamingAnalytics") \
    .master("local[*]") \
    .config("spark.jars.packages", kafka_package) \
    .config("spark.sql.shuffle.partitions", "2") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Load the trained MLlib model
model = PipelineModel.load("saved_lol_model")
print("The trained MLlib model was loaded successfully!")

# 3. Define the schema for incoming JSON data (stream_data.csv columns + event_time)
feature_cols = [
    "blueWardsPlaced", "blueWardsDestroyed", "blueFirstBlood", "blueKills", "blueDeaths",
    "blueAssists", "blueEliteMonsters", "blueDragons", "blueHeralds", "blueTowersDestroyed",
    "blueTotalGold", "blueAvgLevel", "blueTotalExperience", "blueTotalMinionsKilled",
    "blueTotalJungleMinionsKilled", "blueGoldDiff", "blueExperienceDiff", "blueCSPerMin",
    "blueGoldPerMin", "redWardsPlaced", "redWardsDestroyed", "redFirstBlood", "redKills",
    "redDeaths", "redAssists", "redEliteMonsters", "redDragons", "redHeralds",
    "redTowersDestroyed", "redTotalGold", "redAvgLevel", "redTotalExperience",
    "redTotalMinionsKilled", "redTotalJungleMinionsKilled", "redGoldDiff",
    "redExperienceDiff", "redCSPerMin", "redGoldPerMin"
]

schema_fields = [StructField("gameId", DoubleType(), True), StructField("blueWins", DoubleType(), True)]
schema_fields += [StructField(c, DoubleType(), True) for c in feature_cols]
schema_fields += [StructField("event_time", StringType(), True)]
json_schema = StructType(schema_fields)

# 4. Read the live stream from Kafka
raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "lol-matches") \
    .option("startingOffsets", "latest") \
    .load()

# 5. Parse JSON data into columns
parsed_stream = raw_stream.selectExpr("CAST(value AS STRING) as json_str") \
    .select(from_json(col("json_str"), json_schema).alias("data")) \
    .select("data.*")

# 6. Generate predictions with the MLlib pipeline
predictions = model.transform(parsed_stream)

# Extract the Blue team's win probability (index 1) from the probability vector
output_df = predictions.withColumn("probs", vector_to_array(col("probability"))) \
    .select(
        col("event_time"),
        col("gameId").cast("long").alias("gameId"),
        col("blueGoldDiff"),
        col("blueKills"),
        col("redKills"),
        col("blueWins").alias("actual_win"),
        col("prediction").alias("predicted_win"),
        col("probs")[1].alias("blue_win_prob")
    )

# 7. Write micro-batch results to both a Parquet file and the console
def process_batch(batch_df, batch_id):
    if batch_df.count() > 0:
        print(f"\n--- Batch: {batch_id} ({batch_df.count()} records) ---")
        batch_df.select("event_time", "gameId", "blueGoldDiff", "actual_win", "predicted_win", "blue_win_prob").show(truncate=False)
        batch_df.write.mode("append").parquet("output_predictions")

query = output_df.writeStream \
    .foreachBatch(process_batch) \
    .option("checkpointLocation", "checkpoint_dir") \
    .trigger(processingTime="3 seconds") \
    .start()

print("Listening for streaming data... (Press Ctrl+C to stop)")
query.awaitTermination()