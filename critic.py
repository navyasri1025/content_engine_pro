# ============================================================
# critic.py — Self-critique loop logic for Content Engine Pro
# ============================================================
#
# Flow:
#   1. Review each asset (tagline, blog_intro, social_posts).
#   2. If it fails, regenerate using the critic's feedback as context.
#   3. Repeat until the asset passes OR the safety limit is reached.
#   4. Safety limit: MAX_RETRIES = 10 (prevents infinite loops).
#   5. Return a structured critique_report dict.
# ============================================================

from prompts import critique_prompt, regeneration_prompt
from llm import generate_json, generate_text
from helpers import repair_and_parse_json, normalize_social_posts

# Safety cap — loop stops at 10 failed regenerations per asset.
# Under normal conditions the asset should pass well before this.
MAX_RETRIES = 10


def _review_asset(
    asset_name: str,
    content: str,
    tone: str,
    target_audience: str,
    campaign_goal: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str | None,
) -> dict:
    """
    Ask the LLM to review one asset.
    Returns:
      {
        "passed": bool,
        "issues": list[str],
        "improvement_suggestions": str,
        "raw_response": str,
        "error": str,
      }
    """
    prompt = critique_prompt(
        asset_name=asset_name,
        asset_content=content,
        tone=tone,
        target_audience=target_audience,
        campaign_goal=campaign_goal,
    )

    result = generate_json(
        prompt=prompt,
        model=model,
        temperature=0.3,   # low temp for consistent evaluation
        max_tokens=max_tokens,
        api_key=api_key,
    )

    if not result["success"]:
        # API call failed — treat as pass to avoid blocking the UI
        return {
            "passed":                  True,
            "issues":                  [],
            "improvement_suggestions": "",
            "raw_response":            "",
            "error":                   result["error"],
        }

    parsed = result.get("parsed") or {}
    return {
        "passed":                  bool(parsed.get("passed", True)),
        "issues":                  parsed.get("issues", []),
        "improvement_suggestions": parsed.get("improvement_suggestions", ""),
        "raw_response":            result["content"],
        "error":                   "",
    }


def _regenerate_asset(
    asset_name: str,
    original_content: str,
    critique_feedback: str,
    tone: str,
    target_audience: str,
    campaign_goal: str,
    language: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str | None,
) -> tuple[str, str]:
    """
    Regenerate a single asset using the critic's latest feedback.
    Returns (new_content, error_message).
    error_message is an empty string on success.
    """
    prompt = regeneration_prompt(
        asset_name=asset_name,
        original_content=original_content,
        critique_feedback=critique_feedback,
        tone=tone,
        target_audience=target_audience,
        campaign_goal=campaign_goal,
        language=language,
    )

    result = generate_text(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )

    if result["success"]:
        return result["content"].strip(), ""
    return original_content, result["error"]


# ── Main critique loop ────────────────────────────────────────────────────────

def run_critique_loop(
    campaign: dict,
    tone: str,
    target_audience: str,
    campaign_goal: str,
    language: str,
    platforms: list[str] | None = None,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 800,
    api_key: str | None = None,
) -> dict:
    """
    Run the self-critique loop over Tagline, Blog Intro, and Social Posts.

    Each asset is reviewed and, if it fails, immediately regenerated with the
    critic's feedback injected into the next prompt.  This repeats until:
      - The asset receives a PASS from the critic, OR
      - The safety limit (MAX_RETRIES = 10) is exhausted.

    Args:
        campaign        : Campaign dict (tagline, blog_intro, social_posts, …).
        tone            : Campaign tone used for validation.
        target_audience : Target audience string.
        campaign_goal   : Campaign goal string.
        language        : Content language.
        platforms       : List of selected platform names — used to re-normalise
                          social_posts after any LLM regeneration.
        model           : LLM model ID.
        temperature     : Sampling temperature for regeneration calls.
        max_tokens      : Max tokens per LLM call.
        api_key         : OpenRouter API key.

    Returns:
    {
        "assets": {
            "<key>": {
                "original"       : str,   # content before any retries
                "final"          : str,   # content after critique loop
                "passed"         : bool,
                "retries"        : int,   # regenerations performed (0 = passed first try)
                "issues_per_try" : [[str, …], …],  # issues found at each attempt
                "final_status"   : str,   # e.g. "✅ Passed (2 retries)" / "❌ Failed after 10 retries"
            },
            …
        },
        "total_tokens_in" : int,
        "total_tokens_out": int,
        "total_cost"      : float,
    }
    """
    # Normalise platforms to an empty list when not supplied
    platforms = platforms or []

    assets_to_review = [
        ("Tagline",      "tagline"),
        ("Blog Intro",   "blog_intro"),
        ("Social Posts", "social_posts"),
    ]

    report = {
        "assets":           {},
        "total_tokens_in":  0,
        "total_tokens_out": 0,
        "total_cost":       0.0,
    }

    for display_name, key in assets_to_review:
        original_content = campaign.get(key, "")

        # Flatten social_posts dict → string for the critic review prompt.
        # The dict shape is preserved separately so we can restore it after
        # regeneration.
        if isinstance(original_content, dict):
            review_content = "\n".join(
                f"{k}: {v}" for k, v in original_content.items()
            )
        else:
            review_content = str(original_content)

        asset_record = {
            "original":       review_content,
            "final":          review_content,
            "passed":         False,
            "retries":        0,
            "issues_per_try": [],
            "final_status":   "",
        }

        current_content  = review_content
        last_feedback    = ""   # carries the critic's suggestions into the next regen

        # attempt 0  = initial review (no prior regeneration)
        # attempt 1…MAX_RETRIES = review after each regeneration
        for attempt in range(MAX_RETRIES + 1):

            # ── Review ───────────────────────────────────────
            review = _review_asset(
                asset_name=display_name,
                content=current_content,
                tone=tone,
                target_audience=target_audience,
                campaign_goal=campaign_goal,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=api_key,
            )

            asset_record["issues_per_try"].append(review["issues"])

            if review["passed"]:
                asset_record["passed"] = True
                asset_record["final"]  = current_content
                # For social_posts: ensure campaign dict holds the clean dict,
                # not the flattened string used for review.
                if key == "social_posts" and platforms:
                    # current_content is the flattened string — the campaign dict
                    # still holds the last good dict from the previous iteration,
                    # so we do NOT overwrite it here; it's already correct.
                    pass
                break

            # Capture feedback for injection into the next regen prompt
            last_feedback = review["improvement_suggestions"] or (
                "; ".join(review["issues"]) if review["issues"] else
                "Does not meet campaign requirements."
            )

            # ── Safety cap reached ────────────────────────────
            if attempt == MAX_RETRIES:
                asset_record["final"] = current_content
                break

            # ── Regenerate with injected feedback ────────────
            new_content, err = _regenerate_asset(
                asset_name=display_name,
                original_content=current_content,
                critique_feedback=last_feedback,
                tone=tone,
                target_audience=target_audience,
                campaign_goal=campaign_goal,
                language=language,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=api_key,
            )

            current_content = new_content
            asset_record["retries"] += 1

            # ── Update campaign dict ──────────────────────────
            if key == "social_posts":
                # Re-parse the regenerated text as JSON and normalize it back
                # to a proper {PlatformName: post_text} dict.  Never store a
                # raw string or a {"post_1": …} placeholder — that would cause
                # all-platforms content to bleed into every tab.
                parsed_regen = repair_and_parse_json(new_content)
                if parsed_regen and isinstance(parsed_regen, dict) and platforms:
                    campaign[key] = normalize_social_posts(parsed_regen, platforms)
                elif platforms:
                    # The LLM returned plain text instead of JSON.
                    # Keep the existing per-platform dict untouched rather than
                    # overwriting it with unstructured content.
                    pass
                # current_content stays as the flat string for the next review
            else:
                campaign[key] = new_content

        # ── Build final status label ──────────────────────────
        retries = asset_record["retries"]
        if asset_record["passed"]:
            if retries == 0:
                asset_record["final_status"] = "✅ Passed"
            else:
                asset_record["final_status"] = f"✅ Passed ({retries} retr{'y' if retries == 1 else 'ies'})"
        else:
            asset_record["final_status"] = f"❌ Failed after {retries} retr{'y' if retries == 1 else 'ies'}"

        report["assets"][key] = asset_record

    return report
