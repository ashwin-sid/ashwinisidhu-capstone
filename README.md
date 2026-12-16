# RAG Capstone — Week 3

FastAPI service wrapping the Week 2 async LLM pipeline, plus a Streamlit UI.

## Layout

```
api/            FastAPI app (app = api.main:app)
ui/             Streamlit front-end (talks to the API on port 8000)
src/pipeline/   W2 carry-over: settings, logging, fake LLM, pipeline, SQLite store
tests/          pytest suite (4 tests, fully mocked — no network)
scripts/        stress_test.py — concurrent load against /ask
data/           questions.csv
reference/      instructor reference copies (not imported by the app)
notebooks/      course notebooks
RUN_W3.sh       24-step lab verification script
```

## Setup (once)

```bash
cd ~/Documents/Capstone/RAG_Capstone/RAGProject
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_w2.txt -r requirements.txt
```

## Start the API

```bash
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

Docs at http://localhost:8000/docs

### LLM mode

No `OPENAI_API_KEY` → the fake LLM (canned answers, no network). Set a key in
`.env` (see `.env.example`) to make real calls; `USE_FAKE=true` forces fake mode
even with a key.

## Verify it

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask_batched \
     -H "Content-Type: application/json" \
     -d '{"question": "What is RAG?"}'

# streaming
curl -N -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is a vector database?"}'

# validation — all three return 422
curl -X POST http://localhost:8000/ask_batched -H "Content-Type: application/json" -d '{}'
curl -X POST http://localhost:8000/ask_batched -H "Content-Type: application/json" -d '{"q": "hi"}'
curl -X POST http://localhost:8000/ask_batched -H "Content-Type: application/json" -d '{"question": 42}'
```

## Tests

```bash
source .venv/bin/activate
pytest
```

## Streamlit UI (API must be running)

```bash
source .venv/bin/activate
streamlit run ui/app_streamlit.py --server.port 8501
```

## Stress test (API must be running)

```bash
python scripts/stress_test.py --requests 50 --concurrent 10
```

## Batch pipeline (no API server needed)

```bash
python -m src.pipeline.pipeline        # writes results.json + results.db
python -m src.pipeline.query_results --runs
```



WK04
