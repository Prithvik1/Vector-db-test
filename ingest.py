import pandas as pd
import chromadb
# Import the class directly
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import os
from dotenv import load_dotenv

load_dotenv()

# 1. Initialize ChromaDB client and embedding function
# Using a persistent client to store data on disk in the 'db' directory
client = chromadb.PersistentClient(path="db")

# Using the SentenceTransformer embedding function instead of OPENAI to avoid API costs
sentence_transformer_ef = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# 2. Create or get a collection
# get_or_create_collection is idempotent
collection = client.get_or_create_collection(
    name="product_reviews",
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"}
)

# 3. Load data from CSV
try:
    df = pd.read_csv('Musical_instruments_reviews.csv')
    # For demonstration, we'll use a small subset
    df = df.dropna(subset=['reviewText']).sample(n=500, random_state=42)
except FileNotFoundError:
    print("Error: 'Musical_instruments_reviews.csv' not found. Please download the dataset.")
    exit()

# 4. Prepare data for ChromaDB
documents = df['reviewText'].tolist()
metadatas = df[['summary', 'overall']].to_dict('records')
ids = [f"review_{i}" for i in range(len(documents))]

# 5. Add data to the collection
# ChromaDB handles embedding the documents automatically using the provided function.
# The 'add' operation can be slow for large datasets; Chroma supports batching.
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print(f"Successfully added {collection.count()} documents to the 'product_reviews' collection.")

