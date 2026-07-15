# ============================================================
# llm.py — OpenRouter API integration for Content Engine Pro
# ============================================================

import os
import json
import requests
from dotenv import load_dotenv
from helpers import safe_parse_json, estimate_tokens, estimate_cost

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Site headers required by OpenRouter (optional but good practice)
_SITE_URL  = os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501")
_SITE_NAME = os.getenv("OPENROUTER_SITE_NAME", "ContentEnginePro")


# ── Core LLM call ─────────────────────────────────────────────────────────────

def call_llm(
    prompt: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 1500,
    api_key: str | None = None,
) -> dict:
    """
    Send a prompt to OpenRouter and return a result dict:
    {
        "content"  : str,      # raw text response from the model
        "success"  : bool,
        "error"    : str,      # populated on failure
        "tokens_in": int,      # estimated prompt tokens
        "tokens_out": int,     # estimated response tokens
        "cost"     : float,    # estimated USD cost
        "model"    : str,
    }
    """
    key = api_key or os.getenv("OPENROUTER_API_KEY", "")

    result = {
        "content":    "",
        "success":    False,
        "error":      "",
        "tokens_in":  estimate_tokens(prompt),
        "tokens_out": 0,
        "cost":       0.0,
        "model":      model,
    }

    if not key or key == "your_openrouter_api_key_here":
        result["error"] = (
            "OpenRouter API key not set. "
            "Please add your key to the .env file as OPENROUTER_API_KEY=<your_key>."
        )
        return result

    headers = {
        "Authorization":      f"Bearer {key}",
        "Content-Type":       "application/json",
        "HTTP-Referer":       _SITE_URL,
        "X-Title":            _SITE_NAME,
    }

    payload = {
        "model":       model,
        "temperature": temperature,
        "max_tokens":  max_tokens,
        "messages":    [{"role": "user", "content": prompt}],
    }

    try:
        response = requests.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()

        # Extract the assistant message content
        content = data["choices"][0]["message"]["content"]

        # Try to pull actual token counts from the API response
        usage = data.get("usage", {})
        tokens_in  = usage.get("prompt_tokens",     result["tokens_in"])
        tokens_out = usage.get("completion_tokens",  estimate_tokens(content))

        result.update({
            "content":    content,
            "success":    True,
            "tokens_in":  tokens_in,
            "tokens_out": tokens_out,
            "cost":       estimate_cost(prompt, content, model),
        })

    except requests.exceptions.Timeout:
        result["error"] = "Request timed out. OpenRouter did not respond within 60 seconds."
    except requests.exceptions.ConnectionError:
        result["error"] = "Connection error. Check your internet connection."
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else "?"
        try:
            err_body = e.response.json()
            msg = err_body.get("error", {}).get("message", str(e))
        except Exception:
            msg = str(e)
        result["error"] = f"HTTP {status}: {msg}"
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        result["error"] = f"Unexpected API response format: {e}"
    except Exception as e:
        result["error"] = f"Unexpected error: {e}"

    return result


# ── Structured JSON LLM call ──────────────────────────────────────────────────

def call_llm_json(
    prompt: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 1500,
    api_key: str | None = None,
) -> dict:
    """
    Same as call_llm but also parses the response as JSON.
    Result dict additionally contains:
        "parsed" : dict | None   # the parsed JSON object (None if parsing failed)
    """
    result = call_llm(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )
    result["parsed"] = safe_parse_json(result["content"]) if result["success"] else None
    return result


# ── Campaign generation ───────────────────────────────────────────────────────

def generate_campaign(
    prompt: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 1500,
    api_key: str | None = None,
) -> dict:
    """
    Generate the full campaign package from a prompt.
    Returns the call_llm_json result dict.
    """
    return call_llm_json(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )


# ── Text-only LLM calls (critique, voiceover, adaptation) ────────────────────

def generate_text(
    prompt: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 1000,
    api_key: str | None = None,
) -> dict:
    """
    Generate plain-text output (e.g., voiceover script, regenerated asset).
    Returns the standard call_llm result dict.
    """
    return call_llm(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )


def generate_json(
    prompt: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 1000,
    api_key: str | None = None,
) -> dict:
    """
    Generate JSON output (e.g., critique review, channel adaptation).
    Returns the call_llm_json result dict.
    """
    return call_llm_json(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )
