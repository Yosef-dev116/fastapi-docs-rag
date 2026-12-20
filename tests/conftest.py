import os

# retrieval.py builds an OpenAI client at import. The tests never call it.
os.environ.setdefault("OPENAI_API_KEY", "not-a-real-key")
