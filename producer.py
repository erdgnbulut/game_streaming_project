import json
import time
import pandas as pd
from kafka import KafkaProducer

# 1. Kafka producer connection
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

topic_name = "lol-matches"

# 2. Read the live stream data
df = pd.read_csv("stream_data.csv")
print(f"Starting to send {len(df)} match records to the '{topic_name}' topic...")

# 3. Send one row as JSON per second
for index, row in df.iterrows():
    record = row.to_dict()
    
    # Add a real-time streaming timestamp (required for dashboard charts)
    record["event_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    
    producer.send(topic_name, value=record)
    print(f"[{index + 1}/{len(df)}] Sent -> GameID: {int(record['gameId'])} | BlueGoldDiff: {int(record['blueGoldDiff'])}")
    
    time.sleep(1)

producer.flush()
producer.close()