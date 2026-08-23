import os
from google import genai
from dotenv import load_dotenv
load_dotenv()
api_key = os.environ.get("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key)
print("Available Models for generateContent:")
for model in client.models.list():
    # Only show models that support text/content generation
    if "generateContent" in (model.supported_actions or []):
        print(f"- {model.name}")