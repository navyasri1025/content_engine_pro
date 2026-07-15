# ============================================================
# image_gen.py — Hero image generation via Pollinations AI
# ============================================================
#
# Pollinations AI is a free, no-auth image generation service.
# Endpoint: https://image.pollinations.ai/prompt/{encoded_prompt}
# Returns a JPEG image directly.
#
# Docs: https://pollinations.ai
# ============================================================

import re
import time
import urllib.parse
from pathlib import Path

import requests

# ── Output directory ──────────────────────────────────────────────────────────
IMAGE_DIR = Path("assets") / "generated_images"

# ── Pollinations endpoint ─────────────────────────────────────────────────────
POLLINATIONS_URL = "https://image.pollinations.ai/prompt/{prompt}"

# Default image dimensions (Pollinations supports width/height query params)
DEFAULT_WIDTH  = 1280
DEFAULT_HEIGHT = 720
DEFAULT_MODEL  = "flux"   # "flux" = Flux model (high quality, free)


def _ensure_image_dir() -> Path:
    """Create the image output directory if it doesn't exist."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    return IMAGE_DIR


def _safe_filename(product_name: str, suffix: str = ".jpg") -> str:
    """Build a safe filename from a product name."""
    slug = re.sub(r"[^a-z0-9]+", "_", product_name.lower()).strip("_")
    slug = slug[:40] or "hero"
    timestamp = int(time.time())
    return f"{slug}_hero_{timestamp}{suffix}"


def generate_hero_image(
    prompt: str,
    product_name: str = "product",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    model: str = DEFAULT_MODEL,
    timeout: int = 60,
) -> dict:
    """
    Download a hero image from Pollinations AI for the given prompt.

    Args:
        prompt       : Image generation prompt (from campaign hero_image_prompt).
        product_name : Used to build the output filename.
        width        : Image width in pixels (default 1280).
        height       : Image height in pixels (default 720).
        model        : Pollinations model to use (default "flux").
        timeout      : HTTP request timeout in seconds.

    Returns:
    {
        "path"    : str,   # absolute path to saved image (empty on failure)
        "success" : bool,
        "error"   : str,
        "url"     : str,   # the Pollinations URL that was called
        "width"   : int,
        "height"  : int,
    }
    """
    result = {
        "path":    "",
        "success": False,
        "error":   "",
        "url":     "",
        "width":   width,
        "height":  height,
    }

    if not prompt or not prompt.strip():
        result["error"] = "Image prompt is empty."
        return result

    # Build URL — Pollinations accepts the prompt as a URL path segment
    encoded_prompt = urllib.parse.quote(prompt.strip(), safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width={width}&height={height}&model={model}&nologo=true&enhance=true"
    )
    result["url"] = url

    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()

        # Validate that we actually received an image
        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("image/"):
            result["error"] = (
                f"Pollinations returned unexpected content type: {content_type}"
            )
            return result

        # Determine file extension from content type
        ext = ".jpg"
        if "png" in content_type:
            ext = ".png"
        elif "webp" in content_type:
            ext = ".webp"

        image_dir  = _ensure_image_dir()
        filename   = _safe_filename(product_name, ext)
        save_path  = image_dir / filename

        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        result["path"]    = str(save_path)
        result["success"] = True

    except requests.exceptions.Timeout:
        result["error"] = (
            f"Pollinations AI timed out after {timeout}s. "
            "The service may be busy — try again."
        )
    except requests.exceptions.ConnectionError:
        result["error"] = "Connection error. Check your internet connection."
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else "?"
        result["error"] = f"Pollinations HTTP {status}: {e}"
    except OSError as e:
        result["error"] = f"Failed to save image to disk: {e}"
    except Exception as e:
        result["error"] = f"Unexpected error during image generation: {e}"

    return result
