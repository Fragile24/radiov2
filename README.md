# radiov2

Knowledge base scraper, Gemini File Search uploader, and daily delta sync job.

## Setup

Requires Python 3.11+, Git, a [Google Gemini API key](https://aistudio.google.com/apikey), and Docker (optional).

```bash
git clone https://github.com/Fragile24/radiov2.git && cd radiov2
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.sample .env                                  # Set GEMINI_API_KEY (leave GEMINI_STORE_NAME blank on first run)
```

## How to Run Locally

```bash
python -m unittest discover -s tests -v              # Run unit tests
python scrape.py                                     # Scrape articles to data/articles/<slug>.md (--limit 30 for sample)
python upload_vector_store.py                        # Upload Markdown files via Gemini File Search API
python ask_assistant.py                              # Sanity-check assistant (or pass "<question>" / --interactive)
python main.py --report-path artifacts/last_run.json # Run scrape + delta sync job
```

Docker:

```bash
docker build -t radiov2-sync .
docker run --rm -e API_KEY=your_gemini_api_key radiov2-sync main.py
```

## Chunking Strategy

Articles are indexed in Gemini File Search using `white_space_config` (`max_tokens_per_chunk=400`, `max_overlap_tokens=80`, 20% overlap within Gemini's 512-token limit). Each Markdown file includes the article title and `Article URL:` header, and each remote document stores `slug`, `article_url`, and a SHA-256 `content_hash` in `custom_metadata` so daily runs skip unchanged articles and upload only the delta.

## Daily Job Logs

Scheduled daily at `03:00 UTC` via [`.github/workflows/daily-sync.yml`](.github/workflows/daily-sync.yml) (runs tests, builds/executes the `Dockerfile`, logs `added`/`updated`/`skipped`, and uploads `last_run.json`):

- [Daily Knowledge Sync Workflow](https://github.com/Fragile24/radiov2/actions/workflows/daily-sync.yml)
- [Latest Verified Run & Artifact](https://github.com/Fragile24/radiov2/actions/runs/49892968959)

## Assistant Demo

Tested via `python ask_assistant.py` against the API-uploaded Gemini File Search Store using the verbatim system prompt (Google AI Studio's Playground UI does not expose a File Search Store selector):

![Assistant answering how to add a YouTube video with cited URL](assets/assistant-demo.jpg)
