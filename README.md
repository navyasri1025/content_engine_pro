# 🚀 Content Engine Pro

An AI-powered marketing campaign generator that produces a full creative package — tagline, blog introduction, social media posts, hero image, promotional video, voiceover MP3, and multi-channel adaptations — from a single product brief.

Built with [Streamlit](https://streamlit.io) and [OpenRouter](https://openrouter.ai).

---

## Overview

Content Engine Pro takes a product name, description, target audience, campaign goal, tone, and target platforms as input. It then runs a sequential AI pipeline that produces every asset a marketing team needs to launch a campaign, complete with automated quality review and multi-channel rewriting.

---

## Features

| Feature | Description |
|---|---|
| **AI Campaign Tagline** | Generates a punchy, on-brand tagline (max 12 words) |
| **AI Blog Introduction** | Produces a 150–200 word SEO-friendly blog intro |
| **AI Social Media Posts** | Writes one tailored post per selected platform, shown in individual tabs |
| **Hero Image Generation** | Downloads a 1280×720 image from Pollinations AI (Flux model, free, no API key required) |
| **Promotional Video** | Builds a 6-second Ken Burns zoom-in MP4 from the hero image using imageio + ffmpeg |
| **AI Self-Critique Loop** | Reviews each asset against tone, audience, and goal; regenerates up to 10 times if it fails |
| **Voiceover Script** | Converts the blog intro into a 60–90 second spoken-word script |
| **MP3 Audio** | Renders the voiceover script to an MP3 file via gTTS |
| **Audio-Video Merge** | Merges the voiceover MP3 into the promo video using MoviePy |
| **Multi-Channel Adaptation** | Rewrites the campaign for B2B LinkedIn, Gen-Z TikTok, or Parents Facebook |
| **Download Assets** | Export the full campaign as TXT, JSON, or MP3 |
| **Modern Dashboard** | Dark-theme Streamlit UI with cards, tabs, and a generation stats footer |
| **Input Validation** | Catches missing or too-short fields before sending any API requests |
| **Token & Cost Estimation** | Displays estimated token usage and USD cost per generation run |

---

## Pipeline

```
User Input (product brief)
        ↓
  Campaign Tagline
        ↓
  Blog Introduction
        ↓
  Social Media Posts  (one per selected platform)
        ↓
  Hero Image Prompt
        ↓
  Hero Image  (Pollinations AI — Flux)
        ↓
  Video Prompt
        ↓
  Promotional Video  (Ken Burns MP4)
        ↓
  Self-Critique Loop  (review → regenerate if needed)
        ↓
  Voiceover Script
        ↓
  MP3 Audio  (gTTS)
        ↓
  Audio-Video Merge  (MoviePy)
        ↓
  Multi-Channel Adaptation  (optional)
```

---

## Project Structure

```
content_engine_pro/
├── app.py              # Main Streamlit UI — layout, campaign brief form, results dashboard
├── llm.py              # OpenRouter API integration (call_llm, generate_json, generate_text)
├── prompts.py          # All LLM prompt templates (campaign, social posts, critique, voiceover, adaptation)
├── critic.py           # Self-critique loop — review, regenerate, normalise per asset
├── voice.py            # Voiceover script generation + gTTS MP3 export
├── adapter.py          # Multi-channel content adaptation (LinkedIn, TikTok, Facebook)
├── image_gen.py        # Hero image download from Pollinations AI
├── video_gen.py        # Ken Burns promotional video builder + audio-video merge
├── helpers.py          # Token estimation, cost calculation, JSON repair, input validation, download builders
├── .env                # API keys — not committed to version control
├── requirements.txt    # Python dependencies
└── assets/
    ├── audio/          # Generated MP3 voiceover files
    ├── generated_images/   # Downloaded hero images (JPEG)
    └── generated_videos/   # Rendered promotional videos (MP4)
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| [Python 3.10+](https://www.python.org) | Core language |
| [Streamlit](https://streamlit.io) | Web UI framework |
| [OpenRouter](https://openrouter.ai) | Unified LLM API gateway (GPT-4o, Claude, Gemini, Llama, and more) |
| [Pollinations AI](https://pollinations.ai) | Free, no-auth hero image generation (Flux model) |
| [gTTS](https://gtts.readthedocs.io) | Google Text-to-Speech — MP3 voiceover export |
| [MoviePy](https://zulko.github.io/moviepy/) | Audio-video merge |
| [imageio + imageio-ffmpeg](https://imageio.readthedocs.io) | MP4 video encoding (Ken Burns effect) |
| [Pillow](https://pillow.readthedocs.io) | Image processing and frame generation |
| [NumPy](https://numpy.org) | Array operations for video frame construction |
| [requests](https://requests.readthedocs.io) | HTTP calls to OpenRouter and Pollinations AI |
| [python-dotenv](https://saurabh-kumar.com/python-dotenv/) | `.env` file loading |

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/your-username/content_engine_pro.git
cd content_engine_pro
```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Get a free API key at [https://openrouter.ai/keys](https://openrouter.ai/keys).

**5. Run the application**

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` by default.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | ✅ Yes | Your OpenRouter API key. Used for all LLM calls — campaign generation, self-critique, voiceover scripting, and multi-channel adaptation. Get one free at [openrouter.ai/keys](https://openrouter.ai/keys). |

No API key is required for hero image generation — Pollinations AI is free and unauthenticated.
---

## Supported LLM Models

The model is selectable from the sidebar at runtime. All are routed through OpenRouter:

- `openai/gpt-4o-mini` *(default — best price/quality balance)*
- `openai/gpt-4o`
- `openai/gpt-3.5-turbo`
- `anthropic/claude-3-haiku`
- `anthropic/claude-3-sonnet`
- `google/gemini-flash-1.5`
- `meta-llama/llama-3.1-8b-instruct`

---

## Supported Platforms

Social media posts are generated individually for each platform selected in the campaign brief:

**Instagram** · **LinkedIn** · **Twitter/X** · **Facebook** · **TikTok** · **YouTube** · **Email** · **Blog**

---

## Future Enhancements

- **A/B variant generation** — produce two creative variants per asset and let the user pick
- **Scheduled publishing** — connect to Buffer or Hootsuite to schedule posts directly
- **Brand voice profiles** — save and reuse custom tone-of-voice settings per brand
- **Batch campaign mode** — generate campaigns for multiple products in a single run
- **Analytics integration** — pull real campaign performance data to guide tone suggestions
- **Image style presets** — let users pick art direction styles (minimalist, bold, lifestyle, etc.) for Pollinations prompts

---

## License

MIT License
