import os
import requests
import time
import mock_llm
BASE_DELAY=0.05

def call_llm(messages,temperature=0.0,max_tokens=300):
    """
    Send messages to the LLM API and return generated text."""
    headers={
        "Authorization": f"Bearer test-token",
        "Content-Type": "application/json"
    }
    payload={
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens

    }
    mode = os.getenv("LLM_MODE", "mock")

    if mode == "live":
        url = "https://openrouter.ai/api/v1/chat/completions"
        token = os.getenv("OPENROUTER_API_KEY")

        if not token:
            raise RuntimeError("Missing API key")
    else:
        url = mock_llm.URL
        token = "test-token"

    headers["Authorization"] = f"Bearer {token}"

    for attempt in range(4):

        if mode == "mock":
            response = mock_llm.post(
                url, headers=headers, json=payload
            )
        else:
            response = requests.post(
                url, headers=headers, json=payload
            )

        if response.status_code == 200:
            data = response.json()

            finish = data["choices"][0]["finish_reason"]

            if finish == "length":
                print("Warning: Response was truncated")

            return data["choices"][0]["message"]["content"]

        elif response.status_code == 429:
            if attempt < 3:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue

        raise RuntimeError(
            f"API Error: {response.status_code} - {response.text}"
        )

    raise RuntimeError("Maximum retries exceeded")