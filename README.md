# 🚀 Content Engine Pro

AI-powered marketing campaign generator built with Streamlit and OpenRouter.

## Features
- **Campaign Generation** — Tagline, Blog Intro, Social Posts, Image & Video Prompts
- **Self-Critique Loop** — Automatic QA review with up to 2 regeneration retries
- **Voiceover** — Convert blog intro to voiced MP3 via gTTS
- **Multi-Channel Adaptation** — Rewrite for B2B LinkedIn, Gen-Z TikTok, or Parents Facebook
- **Downloads** — Export as TXT, JSON, or MP3

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your OpenRouter API key to .env
OPENROUTER_API_KEY=your_key_here

# 3. Run the app
streamlit run app.py
```

Get a free OpenRouter API key at: https://openrouter.ai/keys

## Project Structure

```
content_engine_pro/
├── app.py          # Main Streamlit UI
├── llm.py          # OpenRouter API calls
├── prompts.py      # All LLM prompt templates
├── critic.py       # Self-critique loop
├── voice.py        # Voiceover + gTTS MP3
├── adapter.py      # Multi-channel adaptation
├── helpers.py      # Utilities (tokens, cost, validation)
├── .env            # API keys (not committed)
├── requirements.txt
└── assets/
    └── audio/      # Generated MP3 files
```
