import os

# The tests never make OpenAI requests.
os.environ.setdefault("OPENAI_API_KEY", "not-a-real-key")
