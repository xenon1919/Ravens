"""End-to-end API smoke test using the shared contracts and mock AI engine."""

from fastapi.testclient import TestClient
from app.main import app


def test_full_revision_radio_flow():
    with TestClient(app) as client:
        # 1. Health
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        # 2. Upload PDF
        res = client.post(
            "/api/documents/upload",
            files={"file": ("biology.pdf", b"%PDF-1.4 mock textbook content", "application/pdf")},
        )
        assert res.status_code == 200
        doc = res.json()
        doc_id = doc["doc_id"]
        topic = doc["topics"][0]

        # 3. Generate two-host episode
        res = client.post(
            "/api/episodes/generate",
            json={"doc_id": doc_id, "topic": topic, "student_id": "test-user"},
        )
        assert res.status_code == 200
        ep = res.json()
        assert len(ep["dialogue"]) >= 2
        assert ep["audio_url"].startswith("/media/audio/")

        # 4. Ask a question (Push-to-Talk / text fallback)
        res = client.post(
            "/api/ask",
            data={"doc_id": doc_id, "student_id": "test-user", "question_text": "How does the Calvin cycle work?"},
        )
        assert res.status_code == 200
        ask_data = res.json()
        assert "Calvin Cycle" in ask_data["updated_profile"]["weak_topics"]

        # 5. Generate & submit quiz -> verify adaptive loop updates profile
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
