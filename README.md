# Ravens

**Inclusive Education — Voice-First AI Study Buddy for India.**

Ravens turns dense Indian textbook PDFs (such as NCERT chapters) into interactive **two-host spoken audio lessons**, **Push-to-Talk voice Q&A**, and **voice-answered adaptive quizzes** across Indian languages (`English (India)`, `Hinglish`, `Hindi`, `Tamil`, `Telugu`, `Bengali`, `Marathi`).

**Runs completely out-of-the-box with zero secret keys** (local PDF extraction + deterministic local RAG retrieval + offline Windows SAPI / cross-platform Browser Two-Voice TTS + Web Speech STT), and seamlessly upgrades to OpenAI + `pgvector` when `OPENAI_API_KEY` and PostgreSQL are configured.

## Quick Start (Zero Secret Keys, No `.env` Required)

### Option A: One-Command Docker Startup (Recommended)
```bash
docker compose up --build
```
Open **`http://localhost:3000`** — starts PostgreSQL + `pgvector`, FastAPI backend, and the React UI with zero secret keys or `.env` file needed. Click **"Try Sample NCERT Chapter"** (or upload any PDF) and speak!

### Option B: Local Dev Without Docker
#### 1. Backend (FastAPI)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`**, click **"Try Sample NCERT Chapter"** (or upload any PDF), and hold **"Hold to Speak Command"** to run the full flow by voice.

### Optional: Full OpenAI RAG + `pgvector` Mode
```bash
docker compose up -d
```
Then set in `backend/.env`:
```env
USE_MOCK_AI=false
OPENAI_API_KEY=your-key-here
DATABASE_URL=postgresql+psycopg://ravens:ravens@localhost:5432/ravens
```

## Run Tests
```bash
cd backend
pytest -v
```

## Team Ownership & Git Branches

| Branch | Owner | Owns |
| :--- | :--- | :--- |
| `main` | Shared (Integrated) | Full integrated prototype (`frontend/`, `backend/app/`, `backend/ai_engine/`) |
| `rishi/app-audio` | **Rishi** | `frontend/`, `backend/app/api/`, `backend/app/audio/`, `backend/app/adaptive/`, `backend/app/db/` |
| `kirti/rag-llm-eval` | **Kirti** | `backend/ai_engine/` (`ingest.py`, `rag.py`, `dialogue.py`, `evals.py`) |
