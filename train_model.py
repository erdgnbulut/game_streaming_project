from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# 1. Initialize the Spark Session
spark = SparkSession.builder \
    .appName("LoLMatchOutcomeTraining") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Read the Dataset
df = spark.read.csv("high_diamond_ranked_10min.csv", header=True, inferSchema=True)
print(f"Total Match Count: {df.count()}")

# 3. Split the data into 80% offline training/testing and 20% live streaming (Kafka simulation)
offline_df, stream_df = df.randomSplit([0.8, 0.2], seed=42)

# Save the 20% stream data (the Producer will read it from here)
stream_df.toPandas().to_csv("stream_data.csv", index=False)
print(f"Matches allocated for live streaming: {stream_df.count()} (saved as stream_data.csv)")

# 4. Split the training and test sets (the 80% portion is divided internally)
train_df, test_df = offline_df.randomSplit([0.8, 0.2], seed=42)

# 5. Identify feature columns (all columns except gameId and the target variable blueWins)
feature_cols = [c for c in df.columns if c not in ["gameId", "blueWins"]]

# 6. MLlib Pipeline Stages (Preprocessing + Model)
assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)
rf = RandomForestClassifier(labelCol="blueWins", featuresCol="features", numTrees=100, maxDepth=6, seed=42)

pipeline = Pipeline(stages=[assembler, scaler, rf])

# 7. Train the Model
print("Training the model...")
model = pipeline.fit(train_df)

# 8. Evaluate on the Test Set
predictions = model.transform(test_df)

auc_eval = BinaryClassificationEvaluator(labelCol="blueWins", metricName="areaUnderROC")
acc_eval = MulticlassClassificationEvaluator(labelCol="blueWins", predictionCol="prediction", metricName="accuracy")
f1_eval = MulticlassClassificationEvaluator(labelCol="blueWins", predictionCol="prediction", metricName="f1")

print(f"\n--- TEST SET RESULTS (Save for your report!) ---")
print(f"AUC      : {auc_eval.evaluate(predictions):.4f}")
print(f"Accuracy : {acc_eval.evaluate(predictions):.4f}")
print(f"F1 Score : {f1_eval.evaluate(predictions):.4f}")

# 9. Save the Trained Pipeline Model
model.write().overwrite().save("saved_lol_model")
print("\nModel successfully saved to 'saved_lol_model'.")

spark.stop()