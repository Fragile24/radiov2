# radiov2

Knowledge base scraper, Gemini File Search uploader, and daily delta sync job.

## Setup

### Prerequisites

- Python 3.11 or newer (tested on Python 3.13 and 3.14)
- Git
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- Docker (optional, for running the container locally)

On Debian, Ubuntu, or WSL, install `python3-venv` if virtual environment creation fails:

```bash
sudo apt update && sudo apt install -y python3-venv
```

### 1. Clone and install dependencies

Linux, macOS, or WSL:

```bash
git clone https://github.com/Fragile24/radiov2.git
cd radiov2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
git clone https://github.com/Fragile24/radiov2.git
cd radiov2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `python3-venv` is unavailable on a restricted Ubuntu or WSL machine without sudo:

```bash
python3 -m venv --without-pip .venv
source .venv/bin/activate
curl -sSfL https://bootstrap.pypa.io/get-pip.py | python
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.sample` to `.env` and add your Gemini API key:

```bash
cp .env.sample .env
```

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_STORE_NAME=
GEMINI_STORE_DISPLAY_NAME=support-knowledge-base
GEMINI_MODEL=gemini-4-hydrogen
```

Leave `GEMINI_STORE_NAME` empty on the first run. The uploader creates the store and logs its `fileSearchStores/...` name for reuse.

## How to Run Locally

With your virtual environment active:

```bash
python -m unittest discover -s tests -v
python scrape.py
python upload_vector_store.py
python ask_assistant.py
python main.py --report-path artifacts/last_run.json
```

Useful flags:

- `python scrape.py --limit 30` scrapes a smaller sample into `data/articles/<slug>.md`
- `python ask_assistant.py "Your question here"` or `python ask_assistant.py --interactive` queries the assistant
- Run with Docker:

```bash
docker build -t radiov2-sync .
docker run --rm -e API_KEY=your_actual_gemini_api_key radiov2-sync main.py
```

## Chunking Strategy

Articles are indexed in Gemini File Search using `white_space_config` with `max_tokens_per_chunk=400` and `max_overlap_tokens=80` (20% overlap, within Gemini's 512-word limit). Each Markdown file includes the article title and `Article URL:` header, and each remote document stores `slug`, `article_url`, and a SHA-256 `content_hash` in `custom_metadata` so daily runs skip unchanged articles and upload only the delta.

## Daily Job Logs

Scheduled daily at `03:00 UTC` via GitHub Actions (`.github/workflows/daily-sync.yml`), which runs the unit tests, builds and executes the `Dockerfile`, logs `added` / `updated` / `skipped` counts, and uploads `daily-sync-report` (`last_run.json`):

- [Daily Knowledge Sync Workflow](https://github.com/Fragile24/radiov2/actions/workflows/daily-sync.yml)
- [Latest Verified Run & Artifact](https://github.com/Fragile24/radiov2/actions/runs/49848790797)

## Assistant Demo

Tested via `python ask_assistant.py` against the API-uploaded Gemini File Search Store using the verbatim system prompt (Google AI Studio's Playground UI does not expose a File Search Store selector):

![Assistant answering how to add a YouTube video with cited URL](assets/assistant-demo.jpg)
