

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



## Notes

- Deep research makes many model + search calls, so a run can take a few minutes;
  the UI streams progress so nothing looks frozen.
- **Never commit `.env`** — it's gitignored. Set keys as host secrets instead.
