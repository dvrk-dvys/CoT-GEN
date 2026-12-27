import pickle
import shutil
import subprocess
import gc
import os
import sys
import multiprocessing as mp
import pandas as pd

from pyspark.sql import SparkSession, DataFrame, Row, Column
from pyspark.sql.functions import explode, col, expr, array_join, upper, left, rank
from pyspark.sql.functions import lit, udf, monotonically_increasing_id
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, BooleanType, ArrayType, LongType, DoubleType, TimestampType, BinaryType
import stanza


# polarity_key = {0:positive, 1:negative, 2:neutral}

class NLPTextAnalyzer:
    """NLP text analyzer using Stanza pipeline for processing text data."""
    
    def __init__(self):
        # Check if stanza resources exist before downloading
        stanza_resources_path = os.path.expanduser('~/stanza_resources')
        en_path = os.path.join(stanza_resources_path, 'en')

        if not os.path.exists(en_path):
            print("Stanza English models not found. Downloading...")
            stanza.download('en', verbose=True)
        else:
            print("Stanza English models found, skipping download.")

        # Initialize pipeline with CPU-only and simpler processors
        try:
            self.nlp = stanza.Pipeline('en', use_gpu=False, processors='tokenize,pos,lemma,depparse,ner')
        except Exception as e:
            print(f"Warning: Failed to initialize full pipeline ({e}). Using minimal pipeline.")
            self.nlp = stanza.Pipeline('en', use_gpu=False, processors='tokenize,pos')


class DataViewer:
    """Data viewer for processing and analyzing pickle and parquet files using PySpark."""
    
    def __init__(self):
        self.spark_session = SparkSession.builder.master("local[*]").appName("DataViewer").getOrCreate()
        self.parquet_df = None
        self.pkl_df = None

    def close_spark_session(self):
        """Close the Spark session and clean up resources."""
        self.spark_session.stop()
        self.parquet_df = None
        self.pkl_df = None

    def read_datafile(self, path):
        """Read pickle file and return the data."""
        if path.endswith('.pkl'):
            with open(path, 'rb') as file:
                data = pickle.load(file)
            return data

    def load_pkl_to_df(self, path, schema, out=False):
        """Load pickle file to Spark DataFrame with given schema."""
        pandas_df = pd.read_pickle(path)
        pandas_df = pd.DataFrame.from_dict(pandas_df)

        # Ensure list format for certain columns
        pandas_df['raw_texts'] = pandas_df['raw_texts'].apply(lambda x: [x] if isinstance(x, str) else x)
        pandas_df['raw_aspect_terms'] = pandas_df['raw_aspect_terms'].apply(lambda x: [x] if isinstance(x, str) else x)

        # Convert to Spark DataFrame
        records = pandas_df.to_dict(orient='records')
        rdd = self.spark_session.sparkContext.parallelize(records)
        spark_df = self.spark_session.createDataFrame(rdd, schema=schema)
        spark_df = spark_df.dropDuplicates(['raw_texts'])

        spark_df.show(n=10, truncate=False)
        if out:
            return spark_df
        else:
            self.pkl_df = spark_df

    def debug_datafile(self, path):
        """Debug parquet file with detailed schema and analysis."""
        if not path.endswith('.parquet'):
            return

        schema = StructType([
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
            StructField("index", LongType(), True),
            StructField("aspect_mask", ArrayType(IntegerType(), True), True),
            StructField("token_ids", ArrayType(IntegerType(), True), True),
            StructField("token_type_ids", ArrayType(IntegerType(), True), True),
            StructField("attention_mask", ArrayType(IntegerType(), True), True),
            StructField("raw_text", StringType(), True),
            StructField("aspect", StringType(), True),
            StructField("implicitness", BooleanType(), True),
            StructField("polarity", IntegerType(), True),
            StructField("shannon_entropy", DoubleType(), True),
            StructField("mutual_information_score", DoubleType(), True),
            StructField("surprisal", DoubleType(), True),
            StructField("perplexity", DoubleType(), True),
            StructField("contextual_mutual_information_score", DoubleType(), True),
            StructField("contextual_surprisal", DoubleType(), True),
            StructField("contextual_perplexity", DoubleType(), True),
        ])

        self.parquet_df = (self.spark_session.read
                          .schema(schema)
                          .parquet(path))

        df_len = self.parquet_df.count()
        print(f'The df length is: {df_len}')
        self.parquet_df.show(n=20, truncate=False)

        # Analyze data by sorting on various metrics
        grooming = self.parquet_df.select(
            "Comment ID", "index", "raw_text", "aspect", "implicitness", "polarity", 
            "shannon_entropy", "mutual_information_score", "surprisal", "perplexity", 
            "contextual_mutual_information_score", "contextual_surprisal", "contextual_perplexity"
        )
        grooming = grooming.orderBy(
            col("perplexity").desc(),
            col("surprisal").desc(),
            col("mutual_information_score").desc(),
            col("contextual_perplexity").desc(),
            col("contextual_surprisal").desc(),
            col("contextual_mutual_information_score").desc(),
        )

    def config_data_vis(self, path):
        """Configure data visualization for complex parquet files."""
        schema = StructType([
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
            StructField("index", LongType(), True),
            StructField("aspect_mask", ArrayType(IntegerType(), True), True),
            StructField("token_ids", ArrayType(IntegerType(), True), True),
            StructField("token_type_ids", ArrayType(IntegerType(), True), True),
            StructField("attention_mask", ArrayType(IntegerType(), True), True),
            StructField("spaCy_tokens", StringType(), False),
            StructField("POS", StringType(), False),
            StructField("POS_tags", StringType(), False),
            StructField("entities", StringType(), False),
            StructField("heads", StringType(), False),
            StructField("labels", StringType(), True),
            StructField("dependencies", StringType(), False),
            StructField("negations", StringType(), True),
            StructField("LDA_aspects", StringType(), False),
            StructField("raw_text", StringType(), True),
            StructField("aspect", StringType(), True),
            StructField("implicitness", BooleanType(), True),
            StructField("polarity", IntegerType(), True),
            StructField("shannon_entropy", DoubleType(), True),
            StructField("mutual_information_score", DoubleType(), True),
            StructField("surprisal", DoubleType(), True),
            StructField("perplexity", DoubleType(), True),
            StructField("contextual_mutual_information_score", DoubleType(), True),
            StructField("contextual_surprisal", DoubleType(), True),
            StructField("contextual_perplexity", DoubleType(), True),
            StructField("input_ids", StringType(), True),
        ])

        self.parquet_df = (self.spark_session.read
                           .schema(schema)
                           .parquet(path))

        df_len = self.parquet_df.count()
        print(f'The df length is: {df_len}')
        self.parquet_df.filter(self.parquet_df.spaCy_tokens.isNotNull()).show(n=5, truncate=False)

    def save_to_parquet(self, parquet_path, df):
        """Save DataFrame to parquet format."""
        df.show(10, truncate=False)
        parquet_df = df.coalesce(1).withColumn("sequential_id", monotonically_increasing_id())
        parquet_df.write.parquet(parquet_path, mode="overwrite")

    def save_to_pkl(self, pkl_path, data):
        """Save data to pickle format."""
        if os.path.exists(pkl_path):
            if os.path.isdir(pkl_path):
                shutil.rmtree(pkl_path)
            elif os.path.isfile(pkl_path):
                os.remove(pkl_path)
        
        with open(pkl_path, 'wb') as f:
            pickle.dump(data, f)

    def output_array(self):
        """Extract comment array from parquet DataFrame."""
        if self.parquet_df is None:
            return None
        text = self.parquet_df.selectExpr("collect_list(Comment) as Comment").collect()[0]["Comment"]
        return text

    @staticmethod
    def df_to_dict(spark_df):
        """Convert Spark DataFrame to dictionary format for ML processing."""
        raw_texts = [row['raw_texts'][0] for row in spark_df.select('raw_texts').collect()]
        raw_aspect_terms = [row['raw_aspect_terms'][0] for row in spark_df.select('raw_aspect_terms').collect()]
        bert_tokens = [row['bert_tokens'] for row in spark_df.select('bert_tokens').collect()]
        aspect_masks = [row['aspect_masks'] for row in spark_df.select('aspect_masks').collect()]
        implicits = [row['implicits'] for row in spark_df.select('implicits').collect()]
        labels = [row['labels'] for row in spark_df.select('labels').collect()]
        
        return {
            'raw_texts': raw_texts,
            'raw_aspect_terms': raw_aspect_terms,
            'bert_tokens': bert_tokens,
            'aspect_masks': aspect_masks,
            'implicits': implicits,
            'labels': labels
        }

    def create_debug_datasets(self, source_file, debug_train_file, debug_test_file, sample_size=10):
        """Create debug datasets with limited sample size."""
        pkl_schema = StructType([
            StructField('raw_texts', ArrayType(StringType(), True), True),
            StructField('raw_aspect_terms', ArrayType(StringType(), True), True),
            StructField('bert_tokens', ArrayType(IntegerType(), True), True),
            StructField('aspect_masks', ArrayType(IntegerType(), True), True),
            StructField('implicits', BooleanType(), True),
            StructField('labels', IntegerType(), True)
        ])
        
        # Load original data
        df = self.load_pkl_to_df(source_file, pkl_schema, out=True)
        
        # Create small debug datasets
        small_train_df = df.limit(sample_size)
        small_test_df = df.limit(sample_size)
        
        # Convert to dictionaries and save
        train_data_dict = self.df_to_dict(small_train_df)
        self.save_to_pkl(debug_train_file, train_data_dict)
        
        test_data_dict = self.df_to_dict(small_test_df)
        self.save_to_pkl(debug_test_file, test_data_dict)
        
        print(f"Created debug train dataset with {len(train_data_dict['raw_texts'])} samples")
        print(f"Created debug test dataset with {len(test_data_dict['raw_texts'])} samples")
        
        return train_data_dict, test_data_dict


if __name__ == '__main__':
    # File paths
    laptops_train_v2_pkl_file = '/Users/jordanharris/Code/CoT-GEN/data/laptops/Laptops_Train_v2_Implicit_Labeled_preprocess_finetune.pkl'
    laptops_test_gold_pkl_file = '/Users/jordanharris/Code/CoT-GEN/data/laptops/Laptops_Test_Gold_Implicit_Labeled_preprocess_finetune.pkl'
    debug_train_v2_pkl_file = '/Users/jordanharris/Code/CoT-GEN/data/debug/Debug_Train_v2_Implicit_Labeled_preprocess_finetune.pkl'
    debug_test_gold_pkl_file = '/Users/jordanharris/Code/CoT-GEN/data/debug/Debug_Test_Gold_Implicit_Labeled_preprocess_finetune.pkl'

    # Initialize viewer
    viewer = DataViewer()
    
    try:
        # Create debug datasets with only 10 rows each
        viewer.create_debug_datasets(
            source_file=laptops_train_v2_pkl_file,
            debug_train_file=debug_train_v2_pkl_file,
            debug_test_file=debug_test_gold_pkl_file,
            sample_size=10
        )
        
    finally:
        # Always close the Spark session
        viewer.close_spark_session()
    
    print("Debug dataset creation completed successfully!")