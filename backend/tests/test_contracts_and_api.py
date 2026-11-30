"""End-to-end API smoke tests for Ravens voice-first core flow (zero secret keys)."""

from fastapi.testclient import TestClient
from app.config import settings
from app.main import app


def test_full_ravens_flow(monkeypatch):
    monkeypatch.setattr(settings, "tts_provider", "mock")
    monkeypatch.setattr(settings, "stt_provider", "mock")
    monkeypatch.setattr(settings, "use_mock_ai", True)

    with TestClient(app) as client:
        # 1. Health
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        # 2. Upload PDF stub & list documents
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

        # 3. Generate two-host episode & verify audio + history
        res = client.post(
            "/api/episodes/generate",
            json={"doc_id": doc_id, "topic": topic, "student_id": "test-user"},
        )
        assert res.status_code == 200
        ep = res.json()
        assert len(ep["dialogue"]) >= 2
        assert ep["audio_url"].startswith("/media/audio/")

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
        assert len(ask_data["qa"]["citations"]) >= 1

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
                "student_answer": "wrong unrelated guess",
            },
        )
        assert res.status_code == 200
        submit_data = res.json()
        assert submit_data["evaluation"]["is_correct"] is False
        assert submit_data["updated_profile"]["tone"] == "storytelling"

        attempts_res = client.get("/api/attempts/test-user")
        assert attempts_res.status_code == 200
        assert len(attempts_res.json()) >= 1

        # 6. Reset adaptive signals
        reset_res = client.post("/api/profile/reset/test-user")
        assert reset_res.status_code == 200
        assert reset_res.json()["weak_topics"] == []
        assert reset_res.json()["tone"] == "casual"


def test_zero_key_sample_ncert_and_voice_commands(monkeypatch):
    monkeypatch.setattr(settings, "tts_provider", "mock")
    monkeypatch.setattr(settings, "stt_provider", "mock")
    monkeypatch.setattr(settings, "use_mock_ai", True)

    with TestClient(app) as client:
        # 1. Load real bundled NCERT sample PDF
        sample_res = client.post("/api/documents/load-sample")
        assert sample_res.status_code == 200
        sample_doc = sample_res.json()
        assert sample_doc["chunk_count"] >= 3
        doc_id = sample_doc["doc_id"]

        # 2. Voice command: teach in Hinglish
        cmd1 = client.post(
            "/api/voice/command",
            data={
                "student_id": "voice-user",
                "doc_id": doc_id,
                "command_text": "Teach me cellular respiration in Hinglish",
            },
        )
        assert cmd1.status_code == 200
        body1 = cmd1.json()
        assert body1["action"] == "episode"
        assert body1["updated_profile"]["language"] == "Hinglish"
        assert "Namaste" in body1["episode"]["dialogue"][0]["text"]

        # 3. Voice command: grounded Q&A from real NCERT PDF text
        cmd2 = client.post(
            "/api/voice/command",
            data={
                "student_id": "voice-user",
                "doc_id": doc_id,
                "command_text": "What does anaerobic respiration in yeast produce?",
            },
        )
        assert cmd2.status_code == 200
        body2 = cmd2.json()
        assert body2["action"] == "qa"
        assert "ethanol" in body2["qa"]["answer_text"].lower()

        # 4. Voice command: quiz me + STT endpoint
        cmd3 = client.post(
            "/api/voice/command",
            data={
                "student_id": "voice-user",
                "doc_id": doc_id,
                "command_text": "Quiz me on photosynthesis",
            },
        )
        assert cmd3.status_code == 200
        assert cmd3.json()["action"] == "quiz"
        assert len(cmd3.json()["quiz"]) >= 1

        stt_res = client.post("/api/stt/transcribe", data={"fallback_text": "ATP and NADPH"})
        assert stt_res.status_code == 200
        assert stt_res.json()["transcript"] == "ATP and NADPH"
