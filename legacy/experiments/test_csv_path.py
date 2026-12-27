#!/usr/bin/env python3
"""
Quick test to verify what file gen_training_data.py is actually reading
"""

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.sql.functions import col
import os

def get_csv_schema():
    return StructType([
        StructField("Comment ID", StringType(), True),
        StructField("Reply to Which Comment", StringType(), True),
        StructField("User ID", StringType(), True),
        StructField("Username", StringType(), True),
        StructField("Nick Name", StringType(), True),
        StructField("Comment", StringType(), True),
        StructField("Comment Time", StringType(), True),
        StructField("Digg Count", IntegerType(), True),
        StructField("Author Digged", StringType(), True),
        StructField("Reply Count", IntegerType(), True),
        StructField("Pinned to Top", StringType(), True),
        StructField("User Homepage", StringType(), True),
    ])

def test_file_path():
    # The exact path from gen_training_data.py
    absa_drift_path = "/Users/jordanharris/Code/CoT-GEN/data/raw/TTCommentExporter-7522631316479790391-3522-comments-replies_cleaned.csv"
    
    print(f"Testing file: {absa_drift_path}")
    print(f"File exists: {os.path.exists(absa_drift_path)}")
    
    if not os.path.exists(absa_drift_path):
        print("❌ File not found!")
        return
    
    spark = SparkSession.builder.appName("PathTest").getOrCreate()
    
    try:
        # Read with same options
        df = (spark.read
              .schema(get_csv_schema())
              .option("quote", '"')
              .option("escape", '"')
              .option("ignoreLeadingWhiteSpace", "true")
              .option("ignoreTrailingWhiteSpace", "true")
              .option("emptyValue", "")
              .option("nullValue", "")
              .csv(absa_drift_path, header=True))
        
        print(f"✅ File loads successfully!")
        print(f"Rows: {df.count()}")
        print(f"Sample data:")
        df.select("Comment ID", "Comment", "Username").show(3, truncate=False)
        
        # Test the specific issue
        non_null_comments = df.filter(col("Comment").isNotNull() & (col("Comment") != "")).count()
        print(f"Non-null comments: {non_null_comments}")
        
    except Exception as e:
        print(f"❌ Error reading file: {e}")
    
    finally:
        spark.stop()

if __name__ == "__main__":
    test_file_path()