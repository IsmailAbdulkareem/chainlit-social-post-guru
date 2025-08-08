import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-flash-2.5")

def generate_tweet():
    prompt = "Write a short tweet for developers under 280 characters."
    response = model.generate_content(prompt)
    return response.text.strip()
