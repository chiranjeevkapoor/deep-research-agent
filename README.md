---
title: Deep Research Agent
emoji: 🔬
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🔬 Deep Research Agent

A multi-agent deep-research system (Gemini + Tavily) with a live web UI. Ask a
question and watch a supervisor agent recursively break it into sub-topics,
search the web, and synthesize a cited Markdown report — streamed to the browser
in real time.

## Architecture

- `deep_research_agent.py` — the recursive agent (supervisor → planner → workers).
- `prompt.py` — the agent prompts.
- `web_app.py` — FastAPI server: streams progress over Server-Sent Events and serves the UI.
- `static/index.html` — single-page frontend (activity feed + rendered report).

## Run locally

```bash
# 1. Create the env file and add your keys
cp .env.example .env      # then edit .env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
python web_app.py         # http://localhost:8000
```

You need two free API keys in `.env`:

- `GEMINI_API_KEY` — https://aistudio.google.com/apikey
- `TAVILY_API_KEY` — https://app.tavily.com (free tier includes monthly searches)

> The CLI mode still works too: `python deep_research_agent.py` runs a one-off
> research job and writes a `.md` file under `research_output/`.

## Deploy free — Hugging Face Spaces (recommended)

Genuinely free, no credit card, and it stores your API keys as secrets.

1. Create an account at https://huggingface.co and click **New → Space**.
2. Choose **Docker** as the SDK (blank template), give it a name, set it Public.
3. Push this folder to the Space's git repo (the `Dockerfile` here is all it needs):
   ```bash
   git clone https://huggingface.co/spaces/<user>/<space-name>
   # copy these files in (excluding .env, research_output/, __pycache__/)
   git add . && git commit -m "deploy" && git push
   ```
4. In the Space, go to **Settings → Variables and secrets** and add two secrets:
   `GEMINI_API_KEY` and `TAVILY_API_KEY`.
5. The Space builds and serves on port 7860 automatically. Open its URL — done.

## Deploy free — Render (alternative)

1. Push this repo to GitHub.
2. On https://render.com → **New → Web Service** → connect the repo.
3. Runtime **Docker** (the `Dockerfile` is detected). Instance type: **Free**.
4. Add environment variables `GEMINI_API_KEY` and `TAVILY_API_KEY`.
5. Deploy. Note: the free tier sleeps after 15 min idle, so the first request
   after a nap is slow.

## Notes

- Deep research makes many model + search calls, so a run can take a few minutes;
  the UI streams progress so nothing looks frozen.
- **Never commit `.env`** — it's gitignored. Set keys as host secrets instead.
