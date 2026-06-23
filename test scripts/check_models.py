# this code is to check what all embedding models are available to me as i am using google gemini's free api key tier for learning purposes

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

#
# Client will automatically pick up GOOGLE_API_KEY from your .env
client = genai.Client()

print("Currently Available Embedding Models:")
for model in client.models.list():
    # Safely filter purely by the model's name instead of relying on metadata attributes
    if "embed" in model.name.lower():
        print(f"- {model.name}")