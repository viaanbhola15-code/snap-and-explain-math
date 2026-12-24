# groq.py  (pip install openai)
import config
from openai import OpenAI

GROQ_URL = "https://api.groq.com/openai/v1"
MODELS = getattr(config, "GROQ_MODELS", ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"])

def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    key = getattr(config, "GROQ_API_KEY", None)
    if not key or key == "YOUR_GROQ_API_KEY":
        return "Error: GROQ_API_KEY missing. Paste your Groq key into the .env file."
    c = OpenAI(api_key=key, base_url=GROQ_URL)

    last_err = None
    for m in MODELS:
        try:
            # gpt-oss models think before they answer; "low" keeps the thinking short so the answer fits
            extra = {"reasoning_effort": "low"} if "gpt-oss" in m else {}
            r = c.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                **extra,
            )
            text = r.choices[0].message.content
            if text and text.strip():
                return text
            last_err = Exception(f"{m} gave an empty answer")  # try the next model
        except Exception as e:
            last_err = e

    return (
        "Groq model failed.\n"
        f"Tried models: {MODELS}\n"
        "Fix:\n"
        "1) Wait a minute and try again (the free plan allows 30 requests a minute).\n"
        "2) Pick another model from https://console.groq.com/docs/models and put it in MODELS in groq.py.\n"
        f"Details: {type(last_err).__name__}: {last_err}"
    )
