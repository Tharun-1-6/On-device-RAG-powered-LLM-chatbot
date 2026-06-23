# This script to to check the connectivity of the model selected using the gemini api key

import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

print("Testing Google API connection directly...")

try:
    # Initialize just the embedding model
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", 
    )
    
    # Try to embed a single, simple sentence
    test_vector = embedding_model.embed_query("This is a simple test sentence.")
    
    print("\SUCCESS!")
    print(f"Google accepted the model string. It generated a vector with {len(test_vector)} dimensions.")

except Exception as e:
    print("\FAILED at the Google API level.")
    print(f"Exact Error: {e}")