import os
from openai import OpenAI

def neural_client():
    base_url = os.getenv("JANE_NEURAL_BASE_URL")
    api_key = os.getenv("JANE_NEURAL_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError("Configure JANE_NEURAL_BASE_URL and JANE_NEURAL_API_KEY.")
    return OpenAI(base_url=base_url, api_key=api_key)

def generate(messages, model=None, temperature=0.4, max_tokens=1200):
    if os.getenv("JANE_NEURAL_CORE_ENABLED", "false").lower() != "true":
        raise RuntimeError("J.A.N.E. Neural Core is disabled.")
    client = neural_client()
    model = model or os.getenv("JANE_NEURAL_MODEL", "jane-neural-core-1.0")
    result = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
    )
    return result.choices[0].message.content or ""
