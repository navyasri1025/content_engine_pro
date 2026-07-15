# ============================================================
# adapter.py — Multi-channel content adaptation for Content Engine Pro
# ============================================================
#
# Supported channels:
#   - B2B LinkedIn  : professional, authoritative, data-driven
#   - Gen-Z TikTok  : casual, trendy, emoji-heavy, hashtags
#   - Parents Facebook: warm, family-oriented, reassuring
#
# NOTE: Hero image prompt and video script prompt are NOT modified.
# ============================================================

from prompts import adaptation_prompt
from llm import generate_json

SUPPORTED_CHANNELS = [
    "B2B LinkedIn",
    "Gen-Z TikTok",
    "Parents Facebook",
]


def adapt_campaign(
    channel: str,
    campaign: dict,
    product_name: str,
    tone: str,
    target_audience: str,
    language: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.8,
    max_tokens: int = 1200,
    api_key: str | None = None,
) -> dict:
    """
    Rewrite the campaign's tagline, blog_intro, and social_posts for a specific channel.

    Args:
        channel        : One of SUPPORTED_CHANNELS
        campaign       : Original campaign dict (tagline, blog_intro, social_posts, ...)
        product_name   : Product name for context
        tone           : Original campaign tone
        target_audience: Original target audience
        language       : Content language
        model          : LLM model ID
        temperature    : Sampling temperature (slightly higher for creative variation)
        max_tokens     : Max tokens for the adaptation call
        api_key        : OpenRouter API key

    Returns:
    {
        "channel"       : str,
        "tagline"       : str,
        "blog_intro"    : str,
        "social_posts"  : dict,
        "success"       : bool,
        "error"         : str,
        "tokens_in"     : int,
        "tokens_out"    : int,
        "cost"          : float,
    }
    """
    if channel not in SUPPORTED_CHANNELS:
        return {
            "channel":     channel,
            "tagline":     "",
            "blog_intro":  "",
            "social_posts": {},
            "success":     False,
            "error":       f"Unsupported channel '{channel}'. Choose from: {SUPPORTED_CHANNELS}",
            "tokens_in":   0,
            "tokens_out":  0,
            "cost":        0.0,
        }

    tagline     = campaign.get("tagline", "")
    blog_intro  = campaign.get("blog_intro", "")
    social_posts = campaign.get("social_posts", {})

    # Ensure social_posts is a dict for the prompt
    if not isinstance(social_posts, dict):
        # Wrap as a single-entry dict with a generic key rather than "post_1"
        social_posts = {"Post": str(social_posts)}

    prompt = adaptation_prompt(
        channel=channel,
        tagline=tagline,
        blog_intro=blog_intro,
        social_posts=social_posts,
        product_name=product_name,
        tone=tone,
        target_audience=target_audience,
        language=language,
    )

    result = generate_json(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )

    # Build return dict
    adapted = {
        "channel":      channel,
        "tagline":      "",
        "blog_intro":   "",
        "social_posts": {},
        "success":      result["success"],
        "error":        result.get("error", ""),
        "tokens_in":    result.get("tokens_in", 0),
        "tokens_out":   result.get("tokens_out", 0),
        "cost":         result.get("cost", 0.0),
    }

    if result["success"] and result.get("parsed"):
        parsed = result["parsed"]
        adapted["tagline"]      = parsed.get("tagline", tagline)
        adapted["blog_intro"]   = parsed.get("blog_intro", blog_intro)
        adapted["social_posts"] = parsed.get("social_posts", social_posts)
    elif result["success"]:
        # Parsing failed — fall back to originals and flag the issue
        adapted["tagline"]      = tagline
        adapted["blog_intro"]   = blog_intro
        adapted["social_posts"] = social_posts
        adapted["success"]      = False
        adapted["error"]        = "Adaptation response could not be parsed as JSON."

    return adapted
