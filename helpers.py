# ============================================================
# helpers.py — Utility functions for Content Engine Pro
# ============================================================

import time
import json
import re
from datetime import datetime


# ── Token & Cost Estimation ──────────────────────────────────────────────────

# Rough approximation: 1 token ≈ 4 characters (GPT-style tokenization)
CHARS_PER_TOKEN = 4

# Cost per 1K tokens (USD) — approximate OpenRouter rates for common models
MODEL_COSTS_PER_1K = {
    "openai/gpt-4o-mini":          {"input": 0.00015, "output": 0.00060},
    "openai/gpt-4o":               {"input": 0.00500, "output": 0.01500},
    "openai/gpt-3.5-turbo":        {"input": 0.00050, "output": 0.00150},
    "anthropic/claude-3-haiku":    {"input": 0.00025, "output": 0.00125},
    "anthropic/claude-3-sonnet":   {"input": 0.00300, "output": 0.01500},
    "google/gemini-flash-1.5":     {"input": 0.00007, "output": 0.00030},
    "meta-llama/llama-3.1-8b-instruct": {"input": 0.00006, "output": 0.00006},
}

DEFAULT_MODEL = "openai/gpt-4o-mini"


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a string."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def estimate_cost(input_text: str, output_text: str, model: str = DEFAULT_MODEL) -> float:
    """
    Estimate API cost in USD for a prompt/response pair.
    Returns cost rounded to 6 decimal places.
    """
    rates = MODEL_COSTS_PER_1K.get(model, MODEL_COSTS_PER_1K[DEFAULT_MODEL])
    input_tokens  = estimate_tokens(input_text)
    output_tokens = estimate_tokens(output_text)
    cost = (input_tokens / 1000 * rates["input"]) + (output_tokens / 1000 * rates["output"])
    return round(cost, 6)


def format_cost(cost: float) -> str:
    """Format a cost float as a human-readable string."""
    if cost < 0.001:
        return f"${cost * 100:.4f}¢"
    return f"${cost:.4f}"


# ── Time Tracking ────────────────────────────────────────────────────────────

class Timer:
    """Simple context manager / manual timer for measuring elapsed time."""

    def __init__(self):
        self._start: float = 0.0
        self._end:   float = 0.0

    def start(self):
        self._start = time.perf_counter()
        return self

    def stop(self) -> float:
        self._end = time.perf_counter()
        return self.elapsed

    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds."""
        if self._end > 0:
            return round(self._end - self._start, 2)
        return round(time.perf_counter() - self._start, 2)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as a readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs    = seconds % 60
    return f"{minutes}m {secs:.0f}s"


# ── JSON Parsing ─────────────────────────────────────────────────────────────

def safe_parse_json(text: str) -> dict | None:
    """
    Robustly parse JSON from LLM output.
    Handles:
      - Pure JSON strings
      - JSON wrapped in markdown code fences (```json ... ```)
      - Leading/trailing whitespace
    Returns a dict on success, None on failure.
    """
    if not text:
        return None

    # Strip markdown fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())

    # Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try to extract the first {...} block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def repair_and_parse_json(text: str) -> dict | None:
    """
    Extended JSON parser that attempts several repair strategies before giving up.

    Repair steps (in order):
      1. Strip markdown fences
      2. Direct json.loads
      3. Extract first {...} block and parse
      4. Remove trailing commas before } or ]
      5. Replace Python-style True/False/None
      6. Wrap bare values in quotes (last resort — handles "key: value" lines)
    """
    if not text:
        return None

    # Step 1: strip fences and whitespace
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())

    def _try(s: str) -> dict | None:
        try:
            result = json.loads(s)
            return result if isinstance(result, dict) else None
        except (json.JSONDecodeError, ValueError):
            return None

    # Step 2: direct parse
    result = _try(cleaned)
    if result is not None:
        return result

    # Step 3: extract first {...} block
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        result = _try(m.group())
        if result is not None:
            return result
        cleaned = m.group()  # work on the extracted block for remaining steps

    # Step 4: remove trailing commas  ,}  ,]
    repaired = re.sub(r",\s*([\}\]])", r"\1", cleaned)
    result = _try(repaired)
    if result is not None:
        return result

    # Step 5: Python literals → JSON literals
    repaired = repaired.replace("True", "true").replace("False", "false").replace("None", "null")
    result = _try(repaired)
    if result is not None:
        return result

    # Step 6: "key": value  where value isn't quoted — wrap in quotes
    repaired = re.sub(
        r'("[\w /()]+"\s*:\s*)([^"\[{\d\-][^,\}\]\n]*)',
        lambda m: m.group(1) + '"' + m.group(2).strip().rstrip(',') + '"',
        repaired,
    )
    result = _try(repaired)
    return result  # None if all steps failed


def normalize_social_posts(raw: dict, platforms: list[str]) -> dict:
    """
    Guarantee that the social_posts dict uses the user's actual platform names
    as keys, regardless of what keys the LLM returned.

    Strategy:
      1. Keys that already exactly match a selected platform → keep as-is.
      2. Keys that contain a platform name (case-insensitive) → rename.
      3. Generic keys (platform_1, post_1, POST_N, …) → map positionally
         to the selected platforms list.
      4. Any content that is a combined "Platform: post text" string →
         split and re-key properly.
    """
    if not raw or not isinstance(raw, dict):
        return {}

    # --- Pass 1: detect combined "PlatformName: post text" values ----------
    # Some models return {"platform_1": "Instagram: <post>", ...}
    expanded: dict[str, str] = {}
    _platform_lower = {p.lower(): p for p in platforms}

    for key, value in raw.items():
        if not isinstance(value, str):
            value = str(value)
        # Check if the value starts with a known platform name followed by : or \n
        m = re.match(r"^([A-Za-z][A-Za-z/ ()]+?)\s*[:\-]\s*(.+)$", value, re.DOTALL)
        if m:
            candidate = m.group(1).strip()
            rest      = m.group(2).strip()
            if candidate.lower() in _platform_lower:
                expanded[_platform_lower[candidate.lower()]] = rest
                continue
        expanded[key] = value

    raw = expanded

    # --- Pass 2: exact-match keys that are already platform names -----------
    result:    dict[str, str] = {}
    used_keys: set[str]       = set()

    for platform in platforms:
        if platform in raw:
            result[platform] = raw[platform]
            used_keys.add(platform)

    # --- Pass 3: case-insensitive / substring match -------------------------
    for platform in platforms:
        if platform in result:
            continue
        platform_lower = platform.lower()
        for key, value in raw.items():
            if key in used_keys:
                continue
            if platform_lower in key.lower() or key.lower() in platform_lower:
                result[platform] = value
                used_keys.add(key)
                break

    # --- Pass 4: positional fallback for generic keys -----------------------
    # Collect remaining values in their original order
    remaining_values = [v for k, v in raw.items() if k not in used_keys]
    remaining_platforms = [p for p in platforms if p not in result]

    for platform, value in zip(remaining_platforms, remaining_values):
        result[platform] = value

    # If we still have unfilled platforms and leftover values, fill them in
    # (handles edge cases where pass 3 consumed out-of-order)
    for platform in platforms:
        if platform not in result:
            result[platform] = ""

    return result


# ── Input Validation ─────────────────────────────────────────────────────────

def validate_campaign_inputs(
    product_name: str,
    product_description: str,
    target_audience: str,
    platforms: list,
) -> list[str]:
    """
    Validate campaign form inputs.
    Returns a list of error message strings (empty list = all valid).
    """
    errors = []

    if not product_name or not product_name.strip():
        errors.append("🚫 Product Name is required.")
    elif len(product_name.strip()) < 2:
        errors.append("🚫 Product Name must be at least 2 characters.")

    if not product_description or not product_description.strip():
        errors.append("🚫 Product Description is required.")
    elif len(product_description.strip()) < 20:
        errors.append("🚫 Product Description is too short (minimum 20 characters).")

    if not target_audience or not target_audience.strip():
        errors.append("🚫 Target Audience is required.")
    elif len(target_audience.strip()) < 5:
        errors.append("🚫 Target Audience description is too short (minimum 5 characters).")

    if not platforms:
        errors.append("🚫 Please select at least one Target Platform.")

    return errors


# ── Download Helpers ──────────────────────────────────────────────────────────

def build_campaign_txt(campaign: dict, metadata: dict) -> str:
    """
    Build a plain-text summary of the campaign for the TXT download.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 60,
        "  CONTENT ENGINE PRO — CAMPAIGN REPORT",
        f"  Generated: {now}",
        "=" * 60,
        "",
        f"Product   : {metadata.get('product_name', '')}",
        f"Audience  : {metadata.get('target_audience', '')}",
        f"Goal      : {metadata.get('campaign_goal', '')}",
        f"Tone      : {metadata.get('tone', '')}",
        f"Language  : {metadata.get('language', '')}",
        f"Platforms : {metadata.get('platforms', '')}",
        "",
        "-" * 60,
        "CAMPAIGN TAGLINE",
        "-" * 60,
        campaign.get("tagline", ""),
        "",
        "-" * 60,
        "BLOG INTRODUCTION",
        "-" * 60,
        campaign.get("blog_intro", ""),
        "",
        "-" * 60,
        "SOCIAL MEDIA POSTS",
        "-" * 60,
    ]

    social = campaign.get("social_posts", {})
    if isinstance(social, dict):
        for k, v in social.items():
            lines.append(f"[{k}]")
            lines.append(v)
            lines.append("")
    else:
        lines.append(str(social))

    lines += [
        "-" * 60,
        "HERO IMAGE PROMPT",
        "-" * 60,
        campaign.get("hero_image_prompt", ""),
        "",
        "-" * 60,
        "VIDEO SCRIPT PROMPT",
        "-" * 60,
        campaign.get("video_script_prompt", ""),
        "",
        "=" * 60,
        f"  Tokens Used  : ~{metadata.get('tokens', 'N/A')}",
        f"  Est. Cost    : {metadata.get('cost', 'N/A')}",
        f"  Gen. Time    : {metadata.get('gen_time', 'N/A')}",
        "=" * 60,
    ]

    return "\n".join(lines)


def build_campaign_json(campaign: dict, critique: dict, adaptation: dict, metadata: dict) -> str:
    """
    Build a structured JSON export of all campaign data.
    """
    export = {
        "metadata": metadata,
        "campaign": campaign,
        "critique": critique,
        "adaptation": adaptation,
        "generated_at": datetime.now().isoformat(),
    }
    return json.dumps(export, indent=2, ensure_ascii=False)


# ── Misc UI Helpers ───────────────────────────────────────────────────────────

def truncate(text: str, max_chars: int = 120) -> str:
    """Truncate long text with an ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def word_count(text: str) -> int:
    """Return word count of a string."""
    return len(text.split()) if text else 0


def available_models() -> list[str]:
    """Return the list of available model IDs."""
    return list(MODEL_COSTS_PER_1K.keys())
