# ============================================================
# voice.py — Voiceover script generation + gTTS MP3 export
# ============================================================

import os
from pathlib import Path
from prompts import voiceover_script_prompt
from llm import generate_text

# Audio output directory (created automatically if it doesn't exist)
AUDIO_DIR = Path("assets") / "audio"


def _ensure_audio_dir() -> Path:
    """Create the audio output directory if it doesn't exist."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    return AUDIO_DIR


def generate_voiceover_script(
    blog_intro: str,
    product_name: str,
    tone: str,
    language: str,
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 600,
    api_key: str | None = None,
) -> dict:
    """
    Use the LLM to convert a blog introduction into a voiceover script.

    Returns:
    {
        "script"  : str,   # the voiceover script
        "success" : bool,
        "error"   : str,
        "tokens_in" : int,
        "tokens_out": int,
        "cost"    : float,
    }
    """
    prompt = voiceover_script_prompt(
        blog_intro=blog_intro,
        product_name=product_name,
        tone=tone,
        language=language,
    )

    result = generate_text(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )

    return {
        "script":     result.get("content", "").strip(),
        "success":    result["success"],
        "error":      result.get("error", ""),
        "tokens_in":  result.get("tokens_in", 0),
        "tokens_out": result.get("tokens_out", 0),
        "cost":       result.get("cost", 0.0),
    }


def text_to_mp3(
    script: str,
    filename: str = "voiceover.mp3",
    language_code: str = "en",
    slow: bool = False,
) -> dict:
    """
    Convert a voiceover script to an MP3 file using gTTS.

    Args:
        script        : The text to convert to speech.
        filename      : Output filename (will be saved in assets/audio/).
        language_code : BCP-47 language code (e.g. "en", "es", "fr").
        slow          : If True, gTTS reads at a slower pace.

    Returns:
    {
        "path"    : str,   # absolute path to the saved MP3 file
        "success" : bool,
        "error"   : str,
    }
    """
    try:
        from gtts import gTTS  # imported here to avoid hard-fail if not installed
    except ImportError:
        return {
            "path":    "",
            "success": False,
            "error":   "gTTS is not installed. Run: pip install gTTS",
        }

    if not script or not script.strip():
        return {
            "path":    "",
            "success": False,
            "error":   "Voiceover script is empty.",
        }

    audio_dir = _ensure_audio_dir()

    # Sanitize filename — only allow alphanumeric, hyphens and underscores
    safe_name = "".join(
        c if c.isalnum() or c in ("-", "_", ".") else "_"
        for c in filename
    )
    if not safe_name.endswith(".mp3"):
        safe_name += ".mp3"

    output_path = audio_dir / safe_name

    try:
        tts = gTTS(text=script, lang=language_code, slow=slow)
        tts.save(str(output_path))
        return {
            "path":    str(output_path),
            "success": True,
            "error":   "",
        }
    except Exception as e:
        return {
            "path":    "",
            "success": False,
            "error":   f"gTTS failed: {e}",
        }


# ── Language code mapping ─────────────────────────────────────────────────────

LANGUAGE_CODE_MAP = {
    "English":    "en",
    "Spanish":    "es",
    "French":     "fr",
    "German":     "de",
    "Italian":    "it",
    "Portuguese": "pt",
    "Hindi":      "hi",
    "Japanese":   "ja",
    "Chinese":    "zh",
    "Arabic":     "ar",
}


def get_language_code(language_name: str) -> str:
    """
    Map a language display name to its BCP-47 code for gTTS.
    Falls back to 'en' for unknown languages.
    """
    return LANGUAGE_CODE_MAP.get(language_name, "en")
