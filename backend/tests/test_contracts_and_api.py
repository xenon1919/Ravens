"""End-to-end API smoke tests for Rishi's backend orchestration, audio, and adaptive loop."""

from fastapi.testclient import TestClient
from app.config import settings
from app.main import app


def test_full_ravens_flow(monkeypatch):
    monkeypatch.setattr(settings, "tts_provider", "mock")
    monkeypatch.setattr(settings, "stt_provider", "mock")

    with TestClient(app) as client:
        # 1. Health
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        # 2. Upload PDF & list documents
        res = client.post(
            "/api/documents/upload",
            files={"file": ("biology.pdf", b"%PDF-1.4 mock textbook content", "application/pdf")},
        )
        assert res.status_code == 200
        doc = res.json()
        doc_id = doc["doc_id"]
        topic = doc["topics"][0]

        docs_res = client.get("/api/documents")
        assert docs_res.status_code == 200
        assert any(d["doc_id"] == doc_id for d in docs_res.json())

        # 3. Generate two-host episode & verify episode history
        res = client.post(
            "/api/episodes/generate",
            json={"doc_id": doc_id, "topic": topic, "student_id": "test-user"},
        )
        assert res.status_code == 200
        ep = res.json()
        assert len(ep["dialogue"]) >= 2
        assert ep["audio_url"].startswith("/media/audio/")

        # Verify generated audio file is served cleanly
        audio_res = client.get(ep["audio_url"])
        assert audio_res.status_code == 200
        assert audio_res.content[:4] == b"RIFF"

        eps_res = client.get("/api/episodes", params={"student_id": "test-user", "doc_id": doc_id})
        assert eps_res.status_code == 200
        assert len(eps_res.json()) >= 1

        # 4. Ask a question (Push-to-Talk / text fallback)
        res = client.post(
            "/api/ask",
            data={
                "doc_id": doc_id,
                "student_id": "test-user",
                "question_text": "How does the Calvin cycle work?",
            },
        )
        assert res.status_code == 200
        ask_data = res.json()
        assert "Calvin Cycle" in ask_data["updated_profile"]["weak_topics"]

        # 5. Generate & submit quiz -> verify adaptive loop updates profile & logs attempt
        res = client.post(
            "/api/quiz/generate",
            json={"doc_id": doc_id, "topic": topic, "student_id": "test-user", "num_questions": 2},
        )
        assert res.status_code == 200
        questions = res.json()
        assert len(questions) == 2

        res = client.post(
            "/api/quiz/submit",
            json={
                "student_id": "test-user",
                "doc_id": doc_id,
                "question": questions[0],
                "student_answer": "Glucose and Oxygen",
            },
        )
        assert res.status_code == 200
        submit_data = res.json()
        assert submit_data["evaluation"]["is_correct"] is False
        assert submit_data["updated_profile"]["tone"] == "storytelling"

        attempts_res = client.get("/api/attempts/test-user")
        assert attempts_res.status_code == 200
        assert len(attempts_res.json()) >= 1

        # 6. Reset adaptive signals (avoid permanent assumptions)
        reset_res = client.post("/api/profile/reset/test-user")
        assert reset_res.status_code == 200
        assert reset_res.json()["weak_topics"] == []
        assert reset_res.json()["tone"] == "casual"
