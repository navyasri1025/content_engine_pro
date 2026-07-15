# ============================================================
# prompts.py — All LLM prompt templates for Content Engine Pro
# ============================================================

def campaign_generation_prompt(
    product_name: str,
    product_description: str,
    target_audience: str,
    campaign_goal: str,
    tone: str,
    language: str,
    platforms: list[str],
) -> str:
    """
    Master prompt — generates all campaign assets except social posts.
    Social posts are generated separately via social_posts_prompt() to
    guarantee one entry per platform with clean platform-name keys.
    """
    return f"""You are an expert marketing copywriter and campaign strategist.

Generate a marketing campaign package. Respond ONLY with valid JSON.
No markdown fences, no extra text, no comments inside the JSON.

Product Name: {product_name}
Product Description: {product_description}
Target Audience: {target_audience}
Campaign Goal: {campaign_goal}
Tone: {tone}
Language: {language}

Return EXACTLY this JSON structure (fill in the angle-bracket placeholders):
{{
  "tagline": "<punchy campaign tagline, max 12 words>",
  "blog_intro": "<engaging blog introduction, 150-200 words>",
  "hero_image_prompt": "<detailed image generation prompt for DALL-E / Midjourney>",
  "video_script_prompt": "<creative brief for a 30-second promotional video>"
}}

Rules:
- All text in {language}.
- Tone is {tone} throughout.
- Tagline: max 12 words.
- Blog intro: 150-200 words.
- Output ONLY the JSON object — nothing else.
"""


def social_posts_prompt(
    product_name: str,
    product_description: str,
    target_audience: str,
    campaign_goal: str,
    tone: str,
    language: str,
    platforms: list[str],
) -> str:
    """
    Dedicated prompt that returns ONLY the social_posts dict.
    Keys are the exact platform names supplied in `platforms`.
    Keeping this separate from the main campaign prompt prevents the LLM
    from falling back to generic keys like platform_1 / post_1.
    """
    platform_list = "\n".join(f'  - {p}' for p in platforms)

    # Build the expected JSON shape explicitly so the model has zero ambiguity
    expected_keys = ",\n".join(
        f'  "{p}": "<{p}-appropriate post>"' for p in platforms
    )

    return f"""You are an expert social media copywriter.

Write one social media post for EACH of the following platforms.
Each post must be tailored to that platform's style, length, and audience.

Product: {product_name}
Description: {product_description}
Target Audience: {target_audience}
Campaign Goal: {campaign_goal}
Tone: {tone}
Language: {language}

Platforms to write for:
{platform_list}

Return ONLY a valid JSON object — no markdown, no extra text, no comments.
Use the EXACT platform names below as JSON keys:

{{
{expected_keys}
}}

Platform writing guidelines:
- Instagram: visual, emoji-rich, 150-220 chars + hashtags
- LinkedIn: professional, value-driven, 150-300 words
- Twitter/X: punchy, under 280 chars, 1-2 hashtags
- Facebook: conversational, 100-200 words, friendly tone
- TikTok: casual, Gen-Z energy, short, trending hashtags
- YouTube: engaging hook, CTA, 100-150 words
- Email: subject line + body, professional, clear CTA
- Blog: SEO-friendly intro paragraph, 80-120 words

Output ONLY the JSON object with exactly {len(platforms)} key(s). Nothing else.
"""


def critique_prompt(
    asset_name: str,
    asset_content: str,
    tone: str,
    target_audience: str,
    campaign_goal: str,
) -> str:
    """
    Prompt for the self-critique agent to review a single asset.
    Returns a JSON object with pass/fail and detailed feedback.
    """
    return f"""You are a strict marketing QA reviewer.

Evaluate the following {asset_name} against these campaign requirements:
- Tone: {tone}
- Target Audience: {target_audience}
- Campaign Goal: {campaign_goal}

Content to review:
\"\"\"{asset_content}\"\"\"

Check for ALL of the following failure conditions:
1. Wrong tone (does not match "{tone}")
2. Audience mismatch (not suitable for "{target_audience}")
3. Too long (tagline > 12 words; social post > 280 characters)
4. Contradiction (content contradicts the campaign goal)

Respond ONLY with valid JSON — no markdown fences, no extra text:
{{
  "passed": true or false,
  "issues": ["list of specific issues found, empty if passed"],
  "improvement_suggestions": "Specific rewrite instructions if failed, empty string if passed"
}}
"""


def regeneration_prompt(
    asset_name: str,
    original_content: str,
    critique_feedback: str,
    tone: str,
    target_audience: str,
    campaign_goal: str,
    language: str,
) -> str:
    """
    Prompt to regenerate a single asset based on critic feedback.
    """
    return f"""You are an expert marketing copywriter.

Your previous {asset_name} was rejected by the QA reviewer.

Original content:
\"\"\"{original_content}\"\"\"

Reviewer feedback:
\"\"\"{critique_feedback}\"\"\"

Campaign requirements:
- Tone: {tone}
- Target Audience: {target_audience}
- Campaign Goal: {campaign_goal}
- Language: {language}

Rewrite the {asset_name} fixing ALL issues mentioned in the feedback.
Respond ONLY with the improved text — no JSON, no labels, no extra explanation.
"""


def voiceover_script_prompt(
    blog_intro: str,
    product_name: str,
    tone: str,
    language: str,
) -> str:
    """
    Converts a blog introduction into a natural voiceover script.
    """
    return f"""You are a professional voiceover scriptwriter.

Convert the following blog introduction into a natural, engaging voiceover script
suitable for a {tone} audio advertisement.

Product: {product_name}
Language: {language}

Blog Introduction:
\"\"\"{blog_intro}\"\"\"

Instructions:
- Write in spoken, conversational language (avoid jargon).
- Add natural pauses using "..." where appropriate.
- Keep it between 60-90 seconds when read aloud (approx. 150-225 words).
- Start with a hook sentence.
- End with a clear call-to-action.
- Do NOT include stage directions like [pause] or [music].
- Respond with ONLY the voiceover script text.
"""


def adaptation_prompt(
    channel: str,
    tagline: str,
    blog_intro: str,
    social_posts: dict,
    product_name: str,
    tone: str,
    target_audience: str,
    language: str,
) -> str:
    """
    Rewrites campaign assets (tagline, blog, social posts) for a specific channel.
    Image and video prompts are NOT modified.
    Social posts keys are preserved as the actual platform names.
    """
    social_str = "\n".join(
        [f"  {k}: {v}" for k, v in social_posts.items()]
    )

    # Build the expected social_posts JSON shape using real platform keys
    # so the LLM returns {"Instagram": "...", "LinkedIn": "..."} not post_1/post_2
    expected_social_keys = ",\n".join(
        f'    "{k}": "<adapted {k} post>"' for k in social_posts.keys()
    )

    channel_guides = {
        "B2B LinkedIn": (
            "professional, authoritative, data-driven, business-value focused. "
            "Use industry terminology. LinkedIn posts should be 150-300 words."
        ),
        "Gen-Z TikTok": (
            "casual, trendy, energetic, emoji-heavy, uses Gen-Z slang. "
            "TikTok captions should be short (50-100 words) with relevant hashtags."
        ),
        "Parents Facebook": (
            "warm, trustworthy, family-oriented, reassuring. "
            "Facebook posts should be conversational (100-200 words)."
        ),
    }

    style_guide = channel_guides.get(channel, "appropriate for the platform")

    return f"""You are a multi-channel content strategist.

Adapt the following campaign assets for the {channel} channel.
Style guide for {channel}: {style_guide}

Product: {product_name}
Original Tone: {tone}
Target Audience: {target_audience}
Language: {language}

Original Assets:
Tagline: {tagline}

Blog Introduction:
{blog_intro}

Social Posts:
{social_str}

Rewrite ALL three assets (tagline, blog_intro, social_posts) for {channel}.
Respond ONLY with valid JSON — no markdown fences, no extra text.
Use the EXACT same platform names as keys in social_posts:
{{
  "tagline": "<adapted tagline>",
  "blog_intro": "<adapted blog introduction>",
  "social_posts": {{
{expected_social_keys}
  }}
}}
"""
