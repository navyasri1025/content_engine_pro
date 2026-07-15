# ============================================================
# app.py — Content Engine Pro | Main Streamlit Application
# ============================================================

import os
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ── Local modules ─────────────────────────────────────────────────────────────
from helpers import (
    validate_campaign_inputs,
    estimate_tokens,
    estimate_cost,
    format_cost,
    format_elapsed,
    build_campaign_txt,
    build_campaign_json,
    available_models,
    Timer,
    repair_and_parse_json,
    normalize_social_posts,
)
from prompts import campaign_generation_prompt, social_posts_prompt
from llm import generate_campaign
from critic import run_critique_loop
from voice import generate_voiceover_script, text_to_mp3, get_language_code
from adapter import adapt_campaign, SUPPORTED_CHANNELS
from image_gen import generate_hero_image
from video_gen import generate_promo_video, merge_audio_into_video

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Content Engine Pro",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---------- global ---------- */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"]          { background: #161b27; border-right: 1px solid #2a2f45; }

/* ---------- cards ---------- */
.card {
    background: linear-gradient(135deg, #1a1f35 0%, #1e2540 100%);
    border: 1px solid #2a3050;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.card-title {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6c7aff;
    margin-bottom: 8px;
}
.card-content {
    color: #d0d6f0;
    font-size: 0.97rem;
    line-height: 1.65;
}
.card-badge-pass { display:inline-block; background:#0d3b2e; color:#2dd4a0; border:1px solid #2dd4a0; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }
.card-badge-fail { display:inline-block; background:#3b1515; color:#f87171; border:1px solid #f87171; border-radius:6px; padding:2px 10px; font-size:0.8rem; font-weight:600; }

/* ---------- footer ---------- */
.footer-bar {
    background: #161b27;
    border: 1px solid #2a3050;
    border-radius: 10px;
    padding: 14px 20px;
    display: flex;
    gap: 32px;
    flex-wrap: wrap;
    align-items: center;
    margin-top: 24px;
}
.footer-item { color: #8890b5; font-size: 0.85rem; }
.footer-item span { color: #a5b4fc; font-weight: 600; }

/* ---------- tagline hero ---------- */
.tagline-hero {
    background: linear-gradient(90deg, #6c7aff22, #a78bfa22);
    border-left: 4px solid #6c7aff;
    border-radius: 8px;
    padding: 18px 22px;
    font-size: 1.35rem;
    font-style: italic;
    color: #e2e8ff;
    margin-bottom: 16px;
}

/* ---------- section header ---------- */
.section-header {
    font-size: 1.05rem;
    font-weight: 700;
    color: #a5b4fc;
    border-bottom: 1px solid #2a3050;
    padding-bottom: 6px;
    margin: 18px 0 12px 0;
}

/* ---------- prompt box ---------- */
.prompt-box {
    background: #0d1120;
    border: 1px dashed #3a4060;
    border-radius: 8px;
    padding: 14px 18px;
    font-family: monospace;
    font-size: 0.85rem;
    color: #7b8ac0;
    line-height: 1.6;
}

/* ---------- hide "Press Enter / Ctrl+Enter to submit" hints ---------- */
div[data-testid="InputInstructions"] { display: none !important; }
.css-pxxe24 { visibility: hidden !important; height: 0 !important; }

/* ---------- social-posts platform tabs ---------- */
/* Tab bar background */
div[data-testid="stTabs"] > div:first-child {
    background: #161b27;
    border-radius: 10px 10px 0 0;
    border: 1px solid #2a3050;
    border-bottom: none;
    padding: 6px 8px 0 8px;
    gap: 4px;
}
/* Individual tab button */
div[data-testid="stTabs"] button[role="tab"] {
    background: transparent;
    color: #6c7a9a;
    border: 1px solid transparent;
    border-radius: 8px 8px 0 0;
    padding: 6px 16px;
    font-size: 0.9rem;
    font-weight: 600;
    transition: color 0.2s, background 0.2s, border-color 0.2s;
}
/* Hover state */
div[data-testid="stTabs"] button[role="tab"]:hover {
    background: #1e2540;
    color: #a5b4fc;
    border-color: #2a3050;
}
/* Active / selected tab */
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: #1a1f35;
    color: #6c7aff;
    border-color: #2a3050;
    border-bottom-color: #1a1f35;
}
/* Tab content panel */
div[data-testid="stTabs"] > div:last-child {
    border: 1px solid #2a3050;
    border-top: none;
    border-radius: 0 0 10px 10px;
    padding: 16px 12px 8px 12px;
    background: #0f1117;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALISATION
# ============================================================

def init_state():
    defaults = {
        "campaign":         None,
        "critique_report":  None,
        "voiceover_script": None,
        "audio_path":       None,
        "image_path":       None,
        "video_path":       None,
        "video_format":     None,
        "final_video_path": None,
        "adaptation":       None,
        "gen_time":         0.0,
        "total_tokens":     0,
        "total_cost":       0.0,
        "form_data":        {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Per-field defaults (survive re-runs without losing input) ─────────────────
_field_defaults = {
    "_f_product_name":        "",
    "_f_product_description": "",
    "_f_target_audience":     "",
    "_f_campaign_goal":       "Increase brand awareness and drive conversions",
    "_f_tone":                "Professional",
    "_f_language":            "English",
    "_f_platforms":           ["Instagram", "LinkedIn"],
}
for _k, _v in _field_defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ============================================================
# API KEY — read from .env only
# ============================================================

api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
if not api_key:
    st.error("OPENROUTER_API_KEY not found in .env. Please configure your .env file.")
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Engine Settings")
    st.divider()

    st.markdown("### 🤖 Model")
    model_choice = st.selectbox(
        "Model", options=available_models(), index=0,
        label_visibility="collapsed",
    )

    st.markdown("### 🌡️ Temperature")
    temperature = st.slider(
        "Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.05,
        label_visibility="collapsed",
        help="Higher = more creative, lower = more focused.",
    )

    st.markdown("### 📏 Max Tokens")
    max_tokens = st.slider(
        "Max Tokens", min_value=500, max_value=4000, value=1500, step=100,
        label_visibility="collapsed",
    )

    st.divider()

    if st.button("🗑️ Clear All Results", use_container_width=True):
        for key in ["campaign", "critique_report", "voiceover_script",
                    "audio_path", "image_path", "video_path", "video_format",
                    "final_video_path", "adaptation", "gen_time", "total_tokens",
                    "total_cost", "form_data"]:
            st.session_state[key] = (
                None if key not in ("gen_time", "total_tokens", "total_cost") else 0
            )
        st.session_state["form_data"] = {}
        st.session_state["_f_product_name"]        = ""
        st.session_state["_f_product_description"] = ""
        st.session_state["_f_target_audience"]     = ""
        st.session_state["_f_campaign_goal"]       = "Increase brand awareness and drive conversions"
        st.session_state["_f_tone"]                = "Professional"
        st.session_state["_f_language"]            = "English"
        st.session_state["_f_platforms"]           = ["Instagram", "LinkedIn"]
        st.rerun()

    st.divider()
    st.markdown(
        "<div style='color:#4a5080;font-size:0.75rem;text-align:center'>"
        "Content Engine Pro v1.0<br>Powered by OpenRouter</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div style='text-align:center; padding: 32px 0 8px 0;'>
  <div style='font-size:2.8rem; font-weight:800;
              background:linear-gradient(90deg,#6c7aff,#a78bfa,#60a5fa);
              -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
    🚀 Content Engine Pro
  </div>
  <div style='color:#6c7a9a; font-size:1.05rem; margin-top:6px;'>
    AI-Powered Campaign Generator · Self-Critique · Multi-Channel Adaptation
  </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ============================================================
# CAMPAIGN INPUT FIELDS
# No st.form — prevents "Press Enter to submit" hints.
# Field values are persisted in session_state across re-runs.
# Generation only starts when the button is explicitly clicked.
# ============================================================

st.markdown("### 📋 Campaign Brief")

col1, col2 = st.columns(2)

with col1:
    product_name = st.text_input(
        "🏷️ Product Name *",
        placeholder="e.g. NovaSleep Pro",
        help="The name of your product or service.",
        key="_f_product_name",
    )
    product_description = st.text_area(
        "📝 Product Description *",
        placeholder="Describe what your product does, its key benefits and unique features...",
        height=120,
        help="Minimum 20 characters.",
        key="_f_product_description",
    )
    target_audience = st.text_input(
        "👥 Target Audience *",
        placeholder="e.g. Working professionals aged 25-40 with sleep issues",
        key="_f_target_audience",
    )

with col2:
    campaign_goal = st.text_input(
        "🎯 Campaign Goal",
        placeholder="e.g. Increase brand awareness and drive sign-ups",
        key="_f_campaign_goal",
    )

    _tone_options = [
        "Professional", "Casual", "Inspirational", "Humorous",
        "Urgent", "Empathetic", "Bold", "Friendly",
    ]
    tone = st.selectbox(
        "🎭 Tone", options=_tone_options,
        index=_tone_options.index(st.session_state["_f_tone"])
              if st.session_state["_f_tone"] in _tone_options else 0,
        key="_f_tone",
    )

    _language_options = [
        "English", "Spanish", "French", "German",
        "Italian", "Portuguese", "Hindi", "Japanese", "Chinese", "Arabic",
    ]
    language = st.selectbox(
        "🌐 Language", options=_language_options,
        index=_language_options.index(st.session_state["_f_language"])
              if st.session_state["_f_language"] in _language_options else 0,
        key="_f_language",
    )

    _platform_options = [
        "Instagram", "LinkedIn", "Twitter/X", "Facebook",
        "TikTok", "YouTube", "Email", "Blog",
    ]
    platforms = st.multiselect(
        "📱 Target Platforms *",
        options=_platform_options,
        default=st.session_state["_f_platforms"],
        help="Select one or more platforms.",
        key="_f_platforms",
    )

st.divider()
generate_btn = st.button(
    "✨ Generate Campaign",
    use_container_width=True,
    type="primary",
)


# ============================================================
# GENERATION PIPELINE
# ============================================================

if generate_btn:
    # ── Validation ────────────────────────────────────────────
    errors = validate_campaign_inputs(
        product_name, product_description, target_audience, platforms
    )
    if errors:
        for err in errors:
            st.error(err)
        st.stop()

    st.session_state["form_data"] = {
        "product_name":        product_name.strip(),
        "product_description": product_description.strip(),
        "target_audience":     target_audience.strip(),
        "campaign_goal":       campaign_goal.strip(),
        "tone":                tone,
        "language":            language,
        "platforms":           platforms,
    }

    # Reset all previous results
    for key in ["campaign", "critique_report", "voiceover_script",
                "audio_path", "image_path", "video_path", "video_format",
                "final_video_path", "adaptation"]:
        st.session_state[key] = None
    st.session_state["total_tokens"] = 0
    st.session_state["total_cost"]   = 0.0

    fd = st.session_state["form_data"]

    # ── Step 1a: Generate campaign text assets ────────────────
    prompt = campaign_generation_prompt(
        product_name=fd["product_name"],
        product_description=fd["product_description"],
        target_audience=fd["target_audience"],
        campaign_goal=fd["campaign_goal"],
        tone=fd["tone"],
        language=fd["language"],
        platforms=fd["platforms"],
    )

    timer = Timer()
    timer.start()

    with st.spinner("🤖 Generating campaign assets…"):
        gen_result = generate_campaign(
            prompt=prompt,
            model=model_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )

    if not gen_result["success"]:
        st.error(f"❌ Campaign generation failed: {gen_result['error']}")
        st.stop()

    campaign_data = gen_result.get("parsed")
    if not campaign_data:
        st.error("❌ The model returned an invalid response. Try again or lower the temperature.")
        st.stop()

    st.session_state["total_tokens"] += gen_result["tokens_in"] + gen_result["tokens_out"]
    st.session_state["total_cost"]   += gen_result["cost"]

    # ── Step 1b: Generate social posts (dedicated call) ───────
    # A separate, laser-focused prompt ensures one entry per platform
    # with the exact platform name as the JSON key.
    with st.spinner("📱 Generating social media posts…"):
        sp_prompt = social_posts_prompt(
            product_name=fd["product_name"],
            product_description=fd["product_description"],
            target_audience=fd["target_audience"],
            campaign_goal=fd["campaign_goal"],
            tone=fd["tone"],
            language=fd["language"],
            platforms=fd["platforms"],
        )
        from llm import generate_json as _gen_json
        sp_result = _gen_json(
            prompt=sp_prompt,
            model=model_choice,
            temperature=temperature,
            max_tokens=800,
            api_key=api_key,
        )

    st.session_state["total_tokens"] += sp_result.get("tokens_in", 0) + sp_result.get("tokens_out", 0)
    st.session_state["total_cost"]   += sp_result.get("cost", 0.0)

    # Parse → repair → normalize social posts
    raw_social = sp_result.get("parsed")
    if not raw_social and sp_result.get("content"):
        raw_social = repair_and_parse_json(sp_result["content"])
    if not raw_social:
        raw_social = {}

    campaign_data["social_posts"] = normalize_social_posts(raw_social, fd["platforms"])

    # ── Step 2: Hero Image (Pollinations AI) ──────────────────
    image_path = None
    hero_prompt = campaign_data.get("hero_image_prompt", "")
    if hero_prompt:
        with st.spinner("🖼️ Generating hero image…"):
            img_result = generate_hero_image(
                prompt=hero_prompt,
                product_name=fd["product_name"],
            )
        if img_result["success"]:
            image_path = img_result["path"]
        else:
            st.warning(f"⚠️ Hero image generation failed: {img_result['error']}")

    # ── Step 3: Promotional Video (Ken Burns) ─────────────────
    video_path   = None
    video_format = None
    if image_path:
        with st.spinner("🎬 Generating promotional video…"):
            vid_result = generate_promo_video(
                image_path=image_path,
                product_name=fd["product_name"],
            )
        if vid_result["success"]:
            video_path   = vid_result["path"]
            video_format = vid_result["format"]
        else:
            st.warning(f"⚠️ Video generation failed: {vid_result['error']}")

    # ── Step 4: Self-critique loop ────────────────────────────
    with st.spinner("🔍 Running self-critique loop…"):
        critique_report = run_critique_loop(
            campaign=campaign_data,
            tone=fd["tone"],
            target_audience=fd["target_audience"],
            campaign_goal=fd["campaign_goal"],
            language=fd["language"],
            platforms=fd["platforms"],
            model=model_choice,
            temperature=temperature,
            max_tokens=800,
            api_key=api_key,
        )

    # ── Step 5: Voiceover script ──────────────────────────────
    with st.spinner("🎙️ Generating voiceover script…"):
        vo_result = generate_voiceover_script(
            blog_intro=campaign_data.get("blog_intro", ""),
            product_name=fd["product_name"],
            tone=fd["tone"],
            language=fd["language"],
            model=model_choice,
            temperature=temperature,
            max_tokens=600,
            api_key=api_key,
        )

    st.session_state["total_tokens"] += vo_result.get("tokens_in", 0) + vo_result.get("tokens_out", 0)
    st.session_state["total_cost"]   += vo_result.get("cost", 0.0)

    # ── Step 6: TTS → MP3 ────────────────────────────────────
    audio_path = None
    if vo_result["success"] and vo_result["script"]:
        with st.spinner("🔊 Generating MP3 voiceover…"):
            lang_code = get_language_code(fd["language"])
            safe_name = "".join(
                c if c.isalnum() else "_" for c in fd["product_name"]
            ).lower()
            mp3_result = text_to_mp3(
                script=vo_result["script"],
                filename=f"{safe_name}_voiceover.mp3",
                language_code=lang_code,
            )
        if mp3_result["success"]:
            audio_path = mp3_result["path"]

    # ── Step 7: Merge voiceover into promo video ──────────────
    final_video_path = None
    if audio_path and video_path and video_format == "mp4":
        with st.spinner("🎞️ Merging voiceover into video…"):
            merge_result = merge_audio_into_video(
                video_path=video_path,
                audio_path=audio_path,
            )
        if merge_result["success"]:
            final_video_path = merge_result["path"]
        else:
            st.warning(f"⚠️ Could not merge audio into video: {merge_result['error']}")

    # ── Persist to session state ──────────────────────────────
    timer.stop()
    st.session_state["campaign"]          = campaign_data
    st.session_state["critique_report"]   = critique_report
    st.session_state["voiceover_script"]  = vo_result.get("script", "")
    st.session_state["audio_path"]        = audio_path
    st.session_state["image_path"]        = image_path
    st.session_state["video_path"]        = video_path
    st.session_state["video_format"]      = video_format
    st.session_state["final_video_path"]  = final_video_path
    st.session_state["gen_time"]          = timer.elapsed


# ============================================================
# RESULTS DASHBOARD
# ============================================================

if st.session_state["campaign"]:
    campaign  = st.session_state["campaign"]
    fd        = st.session_state["form_data"]
    critique  = st.session_state["critique_report"] or {}

    st.divider()
    st.markdown("## 📊 Results Dashboard")

    tab_campaign, tab_critique, tab_voice, tab_adapt = st.tabs([
        "🎯 Campaign", "🔍 Critique", "🎙️ Voiceover", "📡 Adaptation"
    ])

    # ──────────────────────────────────────────────────────────
    # TAB 1 — CAMPAIGN
    # ──────────────────────────────────────────────────────────
    with tab_campaign:

        # Tagline
        tagline = campaign.get("tagline", "")
        st.markdown(
            f'<div class="tagline-hero">✨ {tagline}</div>',
            unsafe_allow_html=True,
        )

        # Blog Intro
        st.markdown('<div class="section-header">📰 Blog Introduction</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card"><div class="card-content">{campaign.get("blog_intro","")}</div></div>',
            unsafe_allow_html=True,
        )

        # Social Posts
        st.markdown('<div class="section-header">📱 Social Media Posts</div>', unsafe_allow_html=True)
        social = campaign.get("social_posts", {})

        # Platform → icon map
        _PLATFORM_ICONS = {
            "Instagram":  "📸",
            "LinkedIn":   "💼",
            "Twitter/X":  "🐦",
            "Facebook":   "📘",
            "TikTok":     "🎵",
            "YouTube":    "▶️",
            "Email":      "📧",
            "Blog":       "✍️",
        }

        if isinstance(social, dict) and social:
            # Always normalize at render time — catches any cached/legacy data
            selected_platforms = fd.get("platforms") or list(social.keys())
            social = normalize_social_posts(social, selected_platforms)

            # Build the list of platforms that actually have content
            active_platforms = [p for p in selected_platforms if social.get(p, "").strip()]

            if active_platforms:
                tab_labels = [
                    f"{_PLATFORM_ICONS.get(p, '📌')} {p}"
                    for p in active_platforms
                ]
                platform_tabs = st.tabs(tab_labels)

                for tab, platform in zip(platform_tabs, active_platforms):
                    with tab:
                        post_text = social.get(platform, "")
                        icon  = _PLATFORM_ICONS.get(platform, "📌")
                        label = f"{icon} {platform}"
                        st.markdown(
                            f'<div class="card">'
                            f'<div class="card-title">{label}</div>'
                            f'<div class="card-content">{post_text}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No social media posts were generated. Try regenerating the campaign.")
        else:
            st.markdown(
                f'<div class="card"><div class="card-content">{social}</div></div>',
                unsafe_allow_html=True,
            )

        # Hero Image Prompt + Hero Image
        st.markdown('<div class="section-header">🖼️ Hero Image Prompt</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="prompt-box">{campaign.get("hero_image_prompt","")}</div>',
            unsafe_allow_html=True,
        )

        img_path = st.session_state.get("image_path")
        if img_path and Path(img_path).exists():
            st.markdown('<div class="section-header">🖼️ Generated Hero Image</div>', unsafe_allow_html=True)
            st.image(img_path, use_container_width=True)
            with open(img_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Hero Image",
                    data=f.read(),
                    file_name=Path(img_path).name,
                    mime="image/jpeg",
                    use_container_width=True,
                )
        else:
            st.info("Hero image will appear here after generation.")

        # Video Script Prompt + Promotional Video
        st.markdown('<div class="section-header">🎬 Video Script Prompt</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="prompt-box">{campaign.get("video_script_prompt","")}</div>',
            unsafe_allow_html=True,
        )

        vid_path   = st.session_state.get("video_path")
        vid_format = st.session_state.get("video_format")
        final_vid  = st.session_state.get("final_video_path")

        if final_vid and Path(final_vid).exists():
            # Final video with voiceover audio
            st.markdown('<div class="section-header">🎞️ Final Video with Voiceover</div>', unsafe_allow_html=True)
            st.video(final_vid)
            with open(final_vid, "rb") as f:
                st.download_button(
                    label="⬇️ Download Final Video (MP4 + Audio)",
                    data=f.read(),
                    file_name="final_video.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
        elif vid_path and Path(vid_path).exists():
            # Silent promo video fallback (no audio merged yet)
            st.markdown('<div class="section-header">🎬 Promotional Video (Ken Burns — silent)</div>', unsafe_allow_html=True)
            if vid_format == "mp4":
                st.video(vid_path)
            else:
                st.image(vid_path, caption="Animated preview (GIF — install imageio-ffmpeg for MP4)", use_container_width=True)
            with open(vid_path, "rb") as f:
                mime_type = "video/mp4" if vid_format == "mp4" else "image/gif"
                st.download_button(
                    label=f"⬇️ Download Promo Video ({vid_format.upper()})",
                    data=f.read(),
                    file_name=Path(vid_path).name,
                    mime=mime_type,
                    use_container_width=True,
                )
        else:
            st.info("Promotional video will appear here after generation.")

        # Downloads
        st.divider()
        st.markdown("#### ⬇️ Downloads")
        dl_col1, dl_col2, dl_col3 = st.columns(3)

        metadata = {
            "product_name":    fd.get("product_name", ""),
            "target_audience": fd.get("target_audience", ""),
            "campaign_goal":   fd.get("campaign_goal", ""),
            "tone":            fd.get("tone", ""),
            "language":        fd.get("language", ""),
            "platforms":       ", ".join(fd.get("platforms", [])),
            "tokens":          st.session_state["total_tokens"],
            "cost":            format_cost(st.session_state["total_cost"]),
            "gen_time":        format_elapsed(st.session_state["gen_time"]),
        }

        with dl_col1:
            st.download_button(
                label="📄 Download TXT",
                data=build_campaign_txt(campaign, metadata),
                file_name=f"{fd.get('product_name','campaign').replace(' ','_')}_campaign.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label="📦 Download JSON",
                data=build_campaign_json(
                    campaign, critique,
                    st.session_state.get("adaptation") or {},
                    metadata,
                ),
                file_name=f"{fd.get('product_name','campaign').replace(' ','_')}_export.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl_col3:
            _ap = st.session_state.get("audio_path")
            if _ap and Path(_ap).exists():
                with open(_ap, "rb") as f:
                    st.download_button(
                        label="🎵 Download MP3",
                        data=f.read(),
                        file_name=Path(_ap).name,
                        mime="audio/mpeg",
                        use_container_width=True,
                    )
            else:
                st.button("🎵 Download MP3", disabled=True, use_container_width=True,
                          help="Generate voiceover first.")

    # ──────────────────────────────────────────────────────────
    # TAB 2 — CRITIQUE
    # ──────────────────────────────────────────────────────────
    with tab_critique:
        st.markdown("### 🔍 Self-Critique Report")
        st.caption("Each asset was evaluated and, if needed, regenerated (up to 2 retries).")

        asset_labels = {
            "tagline":      "🏷️ Tagline",
            "blog_intro":   "📰 Blog Introduction",
            "social_posts": "📱 Social Posts",
        }

        assets_data = critique.get("assets", {})
        if not assets_data:
            st.info("No critique data available. Generate a campaign first.")
        else:
            for key, label in asset_labels.items():
                asset   = assets_data.get(key, {})
                passed  = asset.get("passed", False)
                retries = asset.get("retries", 0)
                status  = asset.get("final_status", "")
                issues_per_try = asset.get("issues_per_try", [])

                badge_class = "card-badge-pass" if passed else "card-badge-fail"
                with st.expander(f"{label} — {status}", expanded=not passed):
                    st.markdown(f'<span class="{badge_class}">{status}</span>', unsafe_allow_html=True)
                    st.markdown(f"**Retries used:** {retries} / 10 (safety limit)")
                    if issues_per_try:
                        st.markdown("**Issues found per attempt:**")
                        for i, issues in enumerate(issues_per_try):
                            lbl = "Initial review" if i == 0 else f"After retry {i}"
                            if issues:
                                st.markdown(f"*{lbl}:*\n" + "\n".join(f"  - {x}" for x in issues))
                            else:
                                st.markdown(f"*{lbl}:* ✅ No issues")
                    st.markdown("**Final content:**")
                    st.markdown(
                        f'<div class="card"><div class="card-content">{asset.get("final","")}</div></div>',
                        unsafe_allow_html=True,
                    )


    # ──────────────────────────────────────────────────────────
    # TAB 3 — VOICEOVER
    # ──────────────────────────────────────────────────────────
    with tab_voice:
        st.markdown("### 🎙️ Voiceover Studio")

        vo_script  = st.session_state.get("voiceover_script", "")
        audio_path = st.session_state.get("audio_path")

        if not vo_script:
            st.info("Voiceover script will appear here after generation.")
        else:
            st.markdown('<div class="section-header">📜 Voiceover Script</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card"><div class="card-content">{vo_script}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="section-header">🔊 Audio Player</div>', unsafe_allow_html=True)
            if audio_path and Path(audio_path).exists():
                with open(audio_path, "rb") as f:
                    audio_bytes = f.read()
                st.audio(audio_bytes, format="audio/mp3")
                st.caption(f"📁 Saved to: `{audio_path}`")
                st.download_button(
                    label="⬇️ Download MP3",
                    data=audio_bytes,
                    file_name=Path(audio_path).name,
                    mime="audio/mpeg",
                )
            else:
                st.warning("⚠️ MP3 generation failed or gTTS is not installed. "
                           "Install it with: `pip install gTTS`")

    # ──────────────────────────────────────────────────────────
    # TAB 4 — MULTI-CHANNEL ADAPTATION
    # ──────────────────────────────────────────────────────────
    with tab_adapt:
        st.markdown("### 📡 Multi-Channel Adaptation")
        st.caption("Rewrite campaign assets for a specific platform audience. "
                   "Image & video prompts are preserved unchanged.")

        channel = st.selectbox(
            "Select Target Channel",
            options=SUPPORTED_CHANNELS,
            key="channel_selector",
        )

        if st.button(f"🔄 Adapt for {channel}", type="primary", key="adapt_btn"):
            with st.spinner(f"✍️ Adapting content for {channel}…"):
                adapt_result = adapt_campaign(
                    channel=channel,
                    campaign=campaign,
                    product_name=fd.get("product_name", ""),
                    tone=fd.get("tone", "Professional"),
                    target_audience=fd.get("target_audience", ""),
                    language=fd.get("language", "English"),
                    model=model_choice,
                    temperature=temperature,
                    max_tokens=1200,
                    api_key=api_key,
                )
            if not adapt_result["success"]:
                st.error(f"❌ Adaptation failed: {adapt_result['error']}")
            else:
                st.session_state["adaptation"] = adapt_result
                st.session_state["total_tokens"] += (
                    adapt_result.get("tokens_in", 0) + adapt_result.get("tokens_out", 0)
                )
                st.session_state["total_cost"] += adapt_result.get("cost", 0.0)

        adaptation = st.session_state.get("adaptation")
        if adaptation and adaptation.get("success"):
            ch = adaptation["channel"]
            st.success(f"✅ Adapted for **{ch}**")

            st.markdown(
                f'<div class="tagline-hero">✨ {adaptation.get("tagline","")}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="section-header">📰 Adapted Blog Introduction</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card"><div class="card-content">{adaptation.get("blog_intro","")}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="section-header">📱 Adapted Social Posts</div>', unsafe_allow_html=True)
            adapted_social = adaptation.get("social_posts", {})
            if isinstance(adapted_social, dict):
                for lbl, content in adapted_social.items():
                    st.markdown(
                        f'<div class="card"><div class="card-title">📌 {lbl}</div>'
                        f'<div class="card-content">{content}</div></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f'<div class="card"><div class="card-content">{adapted_social}</div></div>',
                    unsafe_allow_html=True,
                )
            st.markdown('<div class="section-header">🖼️ Hero Image Prompt (unchanged)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prompt-box">{campaign.get("hero_image_prompt","")}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-header">🎬 Video Script Prompt (unchanged)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prompt-box">{campaign.get("video_script_prompt","")}</div>', unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # FOOTER — Generation Stats
    # ──────────────────────────────────────────────────────────
    gen_time   = st.session_state.get("gen_time", 0.0)
    total_tok  = st.session_state.get("total_tokens", 0)
    total_cost = st.session_state.get("total_cost", 0.0)

    st.markdown(
        f"""
        <div class="footer-bar">
          <div class="footer-item">⏱️ Generation Time &nbsp;<span>{format_elapsed(gen_time)}</span></div>
          <div class="footer-item">🔢 Est. Tokens &nbsp;<span>~{total_tok:,}</span></div>
          <div class="footer-item">💰 Est. Cost &nbsp;<span>{format_cost(total_cost)}</span></div>
          <div class="footer-item" style="margin-left:auto;color:#3a4060">
            Content Engine Pro · {fd.get("language","English")} · {model_choice}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Empty state ───────────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style='text-align:center; padding:60px 20px; color:#3a4565;'>
      <div style='font-size:3.5rem;'>🚀</div>
      <div style='font-size:1.1rem; margin-top:12px;'>
        Fill in the Campaign Brief above and click
        <strong style='color:#6c7aff'>✨ Generate Campaign</strong> to get started.
      </div>
    </div>
    """, unsafe_allow_html=True)
