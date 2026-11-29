# Ravens — RevisionRadio (Hackathon POC)

Two-host AI audio revision platform built around a modular FastAPI monolith, PostgreSQL + pgvector, Push-to-Talk voice Q&A, and an adaptive learning loop.

## Team Ownership & Git Branches

| Branch | Owner | Owns |
| :--- | :--- | :--- |
| `main` | Shared (Merge target) | Base scaffold, `docker-compose.yml`, `backend/app/contracts.py` |
| `rishi/app-audio` | **Rishi** | `frontend/`, `backend/app/api/`, `backend/app/audio/`, `backend/app/adaptive/`, `backend/app/db/` |
| `kirti/rag-llm-eval` | **Kirti** | `backend/ai_engine/` (`ingest.py`, `rag.py`, `dialogue.py`, `evals.py`) |

### Git Workflow
1. Work on your assigned branch (`rishi/app-audio` for Rishi, `kirti/rag-llm-eval` for Kirti).
2. Only touch `backend/app/contracts.py` when both teammates agree on a schema change.
3. Merge into `main` at each milestone:
   ```bash
   git checkout main
   git pull origin main
   git merge --no-ff rishi/app-audio
   git merge --no-ff kirti/rag-llm-eval
   ```

## Quick Start

### 1. Database (PostgreSQL + pgvector)
```bash
docker compose up -d
```
*(Without Docker, the backend automatically falls back to local SQLite for `rishi/app-audio` UI/audio testing.)*

### 2. Backend (FastAPI)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
- By default `USE_MOCK_AI=true` so you can build & demo UI, TTS/STT, and Adaptive Loop immediately.
- Once `backend/ai_engine/` is ready, set `USE_MOCK_AI=false` in `.env`.

### 3. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```

### 4. Run Backend Smoke Tests
```bash
cd backend
pytest
```
