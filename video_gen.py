# ============================================================
# video_gen.py — Promotional MP4 generator (Ken Burns effect)
# ============================================================
#
# Builds a short promotional video from a static hero image by
# applying a Ken Burns zoom-in effect (slow pan + scale).
#
# Dependencies:
#   pip install imageio imageio-ffmpeg Pillow
#
# The video is saved as an H.264 MP4 in assets/generated_videos/.
# Falls back to a GIF if ffmpeg is unavailable.
# ============================================================

import re
import time
from pathlib import Path

import numpy as np

# ── Output directory ──────────────────────────────────────────────────────────
VIDEO_DIR = Path("assets") / "generated_videos"

# ── Default video settings ────────────────────────────────────────────────────
DEFAULT_FPS       = 24          # frames per second
DEFAULT_DURATION  = 6           # seconds
DEFAULT_WIDTH     = 1280        # output width  (px)
DEFAULT_HEIGHT    = 720         # output height (px)
ZOOM_START        = 1.0         # starting zoom factor (1.0 = no zoom)
ZOOM_END          = 1.25        # ending zoom factor   (1.25 = 25% zoom-in)


def _ensure_video_dir() -> Path:
    """Create the video output directory if it doesn't exist."""
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    return VIDEO_DIR


def _safe_filename(product_name: str, ext: str = ".mp4") -> str:
    """Build a safe filename from a product name."""
    slug = re.sub(r"[^a-z0-9]+", "_", product_name.lower()).strip("_")
    slug = slug[:40] or "promo"
    timestamp = int(time.time())
    return f"{slug}_promo_{timestamp}{ext}"


def _load_image_as_array(image_path: str, width: int, height: int) -> np.ndarray:
    """
    Load an image with Pillow, resize to target dimensions, and return
    an RGBA numpy array (H, W, 4) with values in [0, 255].
    """
    from PIL import Image

    img = Image.open(image_path).convert("RGBA")

    # Scale image to cover the target canvas (crop-to-fill, not letterbox)
    img_ratio    = img.width / img.height
    target_ratio = width / height

    if img_ratio > target_ratio:
        # Image is wider than target — fit height, crop width
        new_h = height
        new_w = int(new_h * img_ratio)
    else:
        # Image is taller than target — fit width, crop height
        new_w = width
        new_h = int(new_w / img_ratio)

    img = img.resize((new_w, new_h), Image.LANCZOS)

    # Centre crop
    left = (new_w - width)  // 2
    top  = (new_h - height) // 2
    img  = img.crop((left, top, left + width, top + height))

    return np.array(img)


def _make_ken_burns_frame(
    base_array: np.ndarray,
    progress: float,
    out_width: int,
    out_height: int,
    zoom_start: float,
    zoom_end: float,
) -> np.ndarray:
    """
    Crop a frame from the base image array applying a zoom factor
    interpolated between zoom_start and zoom_end.

    progress : float in [0.0, 1.0]
    Returns  : uint8 RGB array of shape (out_height, out_width, 3)
    """
    from PIL import Image

    zoom = zoom_start + (zoom_end - zoom_start) * progress

    # The crop size is the output size divided by the zoom factor
    crop_w = int(out_width  / zoom)
    crop_h = int(out_height / zoom)

    # Centre the crop
    img_h, img_w = base_array.shape[:2]
    x0 = (img_w - crop_w) // 2
    y0 = (img_h - crop_h) // 2
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    # Clamp to valid range
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img_w, x1), min(img_h, y1)

    cropped = base_array[y0:y1, x0:x1]

    # Resize crop back to output dimensions
    pil_crop = Image.fromarray(cropped).resize(
        (out_width, out_height), Image.LANCZOS
    )

    # Convert to RGB (drop alpha channel if present)
    return np.array(pil_crop.convert("RGB"))


def generate_promo_video(
    image_path: str,
    product_name: str = "product",
    fps: int = DEFAULT_FPS,
    duration: int = DEFAULT_DURATION,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    zoom_start: float = ZOOM_START,
    zoom_end: float = ZOOM_END,
) -> dict:
    """
    Generate a Ken Burns zoom-in promotional MP4 from a static image.

    Args:
        image_path   : Path to the source hero image.
        product_name : Used to build the output filename.
        fps          : Frames per second (default 24).
        duration     : Video duration in seconds (default 6).
        width        : Output video width  (default 1280).
        height       : Output video height (default 720).
        zoom_start   : Starting zoom factor (default 1.0 = full frame).
        zoom_end     : Ending zoom factor   (default 1.25 = 25% zoom-in).

    Returns:
    {
        "path"    : str,   # path to saved MP4 (empty on failure)
        "success" : bool,
        "error"   : str,
        "frames"  : int,   # number of frames written
        "format"  : str,   # "mp4" or "gif"
    }
    """
    result = {
        "path":    "",
        "success": False,
        "error":   "",
        "frames":  0,
        "format":  "",
    }

    if not image_path or not Path(image_path).exists():
        result["error"] = f"Image not found: {image_path}"
        return result

    # ── Import imageio ────────────────────────────────────────────────────────
    try:
        import imageio.v3 as iio
        import imageio
        _has_imageio = True
    except ImportError:
        result["error"] = (
            "imageio is not installed. Run: pip install imageio imageio-ffmpeg"
        )
        return result

    # ── Load & prepare base image ─────────────────────────────────────────────
    try:
        base_array = _load_image_as_array(image_path, width, height)
    except Exception as e:
        result["error"] = f"Failed to load image: {e}"
        return result

    total_frames = fps * duration
    video_dir    = _ensure_video_dir()

    # ── Try MP4 via ffmpeg writer first ───────────────────────────────────────
    mp4_path = video_dir / _safe_filename(product_name, ".mp4")

    try:
        import imageio_ffmpeg  # noqa: F401 — confirms ffmpeg backend is present

        writer_kwargs = {
            "fps": fps,
            "codec": "libx264",
            "quality": 8,           # 0–10, higher = better
            "pixelformat": "yuv420p",  # required for broad compatibility
            "output_params": ["-movflags", "+faststart"],
        }

        with imageio.get_writer(str(mp4_path), **writer_kwargs) as writer:
            for frame_idx in range(total_frames):
                progress = frame_idx / max(total_frames - 1, 1)
                frame    = _make_ken_burns_frame(
                    base_array, progress, width, height, zoom_start, zoom_end
                )
                writer.append_data(frame)

        result["path"]    = str(mp4_path)
        result["success"] = True
        result["frames"]  = total_frames
        result["format"]  = "mp4"
        return result

    except (ImportError, Exception) as mp4_err:
        # ffmpeg not available — fall back to GIF
        pass

    # ── GIF fallback (no ffmpeg needed) ──────────────────────────────────────
    gif_fps      = min(fps, 12)          # cap GIF fps to reduce file size
    gif_frames   = gif_fps * duration
    gif_path     = video_dir / _safe_filename(product_name, ".gif")

    try:
        frames_list = []
        for frame_idx in range(gif_frames):
            progress = frame_idx / max(gif_frames - 1, 1)
            frame    = _make_ken_burns_frame(
                base_array, progress, width // 2, height // 2,
                zoom_start, zoom_end
            )
            frames_list.append(frame)

        iio.imwrite(
            str(gif_path),
            frames_list,
            extension=".gif",
            loop=0,                   # 0 = loop forever
            duration=1000 // gif_fps, # ms per frame
        )

        result["path"]    = str(gif_path)
        result["success"] = True
        result["frames"]  = gif_frames
        result["format"]  = "gif"
        return result

    except Exception as gif_err:
        result["error"] = (
            f"MP4 generation failed and GIF fallback also failed.\n"
            f"MP4 error: {mp4_err}\nGIF error: {gif_err}\n\n"
            "Install ffmpeg support: pip install imageio-ffmpeg"
        )
        return result



# ============================================================
# merge_audio_into_video — Combine MP4 + MP3 using MoviePy
# ============================================================

FINAL_VIDEO_PATH = VIDEO_DIR / "final_video.mp4"


def merge_audio_into_video(
    video_path: str,
    audio_path: str,
) -> dict:
    """
    Merge an existing silent MP4 with an MP3 voiceover using MoviePy.
    The audio is trimmed or looped to match the video duration.
    The result is saved to assets/generated_videos/final_video.mp4.

    Args:
        video_path : Path to the silent MP4 produced by generate_promo_video().
        audio_path : Path to the MP3 voiceover produced by text_to_mp3().

    Returns:
    {
        "path"    : str,   # path to final merged MP4 (empty on failure)
        "success" : bool,
        "error"   : str,
    }
    """
    result = {"path": "", "success": False, "error": ""}

    if not video_path or not Path(video_path).exists():
        result["error"] = f"Video file not found: {video_path}"
        return result

    if not audio_path or not Path(audio_path).exists():
        result["error"] = f"Audio file not found: {audio_path}"
        return result

    # ── Import MoviePy (lazy — avoids hard crash if not installed) ────────────
    try:
        from moviepy import VideoFileClip, AudioFileClip
    except ImportError:
        try:
            # moviepy v1.x import path
            from moviepy.editor import VideoFileClip, AudioFileClip
        except ImportError:
            result["error"] = (
                "MoviePy is not installed. "
                "Run: pip install moviepy"
            )
            return result

    _ensure_video_dir()
    out_path = str(FINAL_VIDEO_PATH)

    try:
        video_clip = VideoFileClip(video_path)
        audio_clip = AudioFileClip(audio_path)

        # Trim audio to video length, or loop if audio is shorter
        vid_duration = video_clip.duration
        aud_duration = audio_clip.duration

        if aud_duration > vid_duration:
            audio_clip = audio_clip.subclipped(0, vid_duration)
        elif aud_duration < vid_duration:
            # Loop audio to fill the video
            from moviepy import concatenate_audioclips
            loops  = int(vid_duration / aud_duration) + 1
            clips  = [audio_clip] * loops
            audio_clip = concatenate_audioclips(clips).subclipped(0, vid_duration)

        final = video_clip.with_audio(audio_clip)
        final.write_videofile(
            out_path,
            codec="libx264",
            audio_codec="aac",
            temp_audiofile="temp_audio.m4a",
            remove_temp=True,
            logger=None,          # suppress MoviePy progress bars in Streamlit
        )

        video_clip.close()
        audio_clip.close()
        final.close()

        result["path"]    = out_path
        result["success"] = True

    except Exception as e:
        result["error"] = f"MoviePy merge failed: {e}"

    return result
