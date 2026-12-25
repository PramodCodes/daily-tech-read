# daily-tech-read

An AI news agent in plain Python. It calls Gemini in a loop, fetches live news with tools, prints every step, and saves the best items to one Markdown file per day.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Create a `.env` file next to `agent.py`. Git ignores it, so the key stays on your computer.

```
GEMINI_API_KEY=your-key-here
```

To stay on the free tier, create the key in a project without billing in [AI Studio](https://aistudio.google.com/apikey). The model is `gemini-3.5-flash-lite` unless you set `GEMINI_MODEL`.

## Run

```
python agent.py
python agent.py "Any new open-source LLM repos this week?"
```

Results go to `digests/YYYY-MM-DD.md`. A second run on the same day merges into that file and skips duplicates.

Each run ends with a report: which sources worked or failed, how many LLM replies were good or bad, and which invented links were blocked. It can't tell whether the wording of the answer is accurate, so check important items at their link.

To save a console log as well:

```
mkdir -p logs
python agent.py | tee logs/example-1.txt
```

## Tools

| Tool | What it does |
|---|---|
| `get_feed_posts` | Newest posts from up to 5 of the feeds in [`sources.json`](sources.json) |
| `search_hn_stories` | Recent Hacker News stories for a keyword |
| `get_hf_trending_papers` | Popular papers on Hugging Face |
| `get_new_github_repos` | Most-starred new GitHub repos for a topic |
| `save_to_daily_file` | Saves chosen items to today's file |

## Tests

These use made-up replies and websites, so they need no key or network.

```
python -m unittest
```

## Docs

- [PRD](docs/PRD.md)
- [Sources to read manually](READ_MANUALLY.md)
