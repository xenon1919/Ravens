import { useEffect, useRef, useState } from "react";
import {
  API_BASE,
  askQuestion,
  DocumentInfo,
  EpisodeResponse,
  fetchProfile,
  generateEpisode,
  generateQuiz,
  QuizQuestion,
  saveProfile,
  StudentProfile,
  submitQuizAnswer,
  uploadPdf,
} from "./api";

export default function App() {
  const [profile, setProfile] = useState<StudentProfile | null>(null);
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [topic, setTopic] = useState("");
  const [episode, setEpisode] = useState<EpisodeResponse | null>(null);

  const [questionText, setQuestionText] = useState("");
  const [qaResult, setQaResult] = useState<{
    transcript: string;
    answer_text: string;
    answer_audio_url: string;
    citations: string[];
  } | null>(null);
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [quiz, setQuiz] = useState<QuizQuestion[]>([]);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [feedback, setFeedback] = useState<Record<string, string>>({});
  const [status, setStatus] = useState("Upload a textbook PDF to start.");

  useEffect(() => {
    fetchProfile().then(setProfile).catch(console.error);
  }, []);

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setStatus("Uploading and indexing PDF...");
    try {
      const uploaded = await uploadPdf(file);
      setDoc(uploaded);
      setTopic(uploaded.topics[0] || "Overview");
      setStatus(`Indexed ${uploaded.filename} (${uploaded.chunk_count} chunks)`);
    } catch (err) {
      setStatus(`Upload failed: ${String(err)}`);
    }
  }

  async function handleGenerateEpisode() {
    if (!doc || !topic) return;
    setStatus("Generating two-host RevisionRadio episode...");
    try {
      if (profile) await saveProfile(profile);
      const ep = await generateEpisode(doc.doc_id, topic);
      setEpisode(ep);
      setStatus("Episode ready!");
    } catch (err) {
      setStatus(`Episode error: ${String(err)}`);
    }
  }

  async function startPushToTalk() {
    if (!doc) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      rec.ondataavailable = (ev) => chunksRef.current.push(ev.data);
      rec.onstop = async () => {
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        stream.getTracks().forEach((t) => t.stop());
        setStatus("Transcribing & retrieving grounded answer...");
        const res = await askQuestion(doc.doc_id, {
          audioBlob: blob,
          questionText: questionText || undefined,
        });
        setQaResult({
          transcript: res.transcript,
          answer_text: res.qa.answer_text,
          answer_audio_url: res.answer_audio_url,
          citations: res.qa.citations,
        });
        setProfile(res.updated_profile);
        setStatus("Answered! Adaptive profile updated.");
      };
      recorderRef.current = rec;
      rec.start();
      setRecording(true);
    } catch {
      setStatus("Mic unavailable—type your question below instead.");
    }
  }

  function stopPushToTalk() {
    recorderRef.current?.stop();
    setRecording(false);
  }

  async function handleTextAsk() {
    if (!doc || !questionText.trim()) return;
    setStatus("Asking grounded RAG engine...");
    const res = await askQuestion(doc.doc_id, { questionText });
    setQaResult({
      transcript: res.transcript,
      answer_text: res.qa.answer_text,
      answer_audio_url: res.answer_audio_url,
      citations: res.qa.citations,
    });
    setProfile(res.updated_profile);
    setStatus("Answered!");
  }

  async function handleLoadQuiz() {
    if (!doc || !topic) return;
    const qs = await generateQuiz(doc.doc_id, topic);
    setQuiz(qs);
    setFeedback({});
  }

  async function handleQuizSubmit(q: QuizQuestion) {
    if (!doc) return;
    const ans = answers[q.question_id] || "";
    const res = await submitQuizAnswer(doc.doc_id, q, ans);
    setFeedback((prev) => ({
      ...prev,
      [q.question_id]: `${res.evaluation.is_correct ? "Correct" : "Needs review"} (${Math.round(
        res.evaluation.score * 100
      )}%): ${res.evaluation.feedback}`,
    }));
    setProfile(res.updated_profile);
  }

  return (
    <div className="container">
      <header>
        <div>
          <h1>Ravens — RevisionRadio</h1>
          <small>{status}</small>
        </div>
        <span className="badge">Hackathon POC</span>
      </header>

      <div className="grid">
        <div>
          <section className="card">
            <h2>1. Textbook PDF & Topic</h2>
            <div className="row">
              <input type="file" accept="application/pdf" onChange={handleFileUpload} />
              {doc && (
                <select value={topic} onChange={(e) => setTopic(e.target.value)}>
                  {doc.topics.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              )}
              <button disabled={!doc} onClick={handleGenerateEpisode}>
                Generate Two-Host Lesson
              </button>
            </div>
          </section>

          {episode && (
            <section className="card">
              <h2>2. Two-Host Audio Player</h2>
              <audio controls src={`${API_BASE}${episode.audio_url}`} style={{ width: "100%" }} />
              <div style={{ marginTop: 12 }}>
                {episode.dialogue.map((turn, idx) => (
                  <div className="turn" key={idx}>
                    <span className="badge">{turn.speaker === "host_a" ? "Host A" : "Host B"}</span>
                    <span>{turn.text}</span>
                  </div>
                ))}
              </div>
            </section>
          )}

          <section className="card">
            <h2>3. Push-to-Talk Voice Q&A</h2>
            <div className="row">
              <button
                disabled={!doc}
                className={recording ? "ptt-active" : ""}
                onMouseDown={startPushToTalk}
                onMouseUp={stopPushToTalk}
              >
                {recording ? "Release to Send" : "Hold to Talk"}
              </button>
              <input
                type="text"
                placeholder="Or type a question..."
                value={questionText}
                onChange={(e) => setQuestionText(e.target.value)}
                style={{ flex: 1 }}
              />
              <button disabled={!doc || !questionText.trim()} onClick={handleTextAsk}>
                Ask
              </button>
            </div>
            {qaResult && (
              <div className="turn" style={{ marginTop: 12 }}>
                <p>
                  <strong>You asked:</strong> {qaResult.transcript}
                </p>
                <p>{qaResult.answer_text}</p>
                <small>Citations: {qaResult.citations.join(", ")}</small>
                <audio
                  controls
                  src={`${API_BASE}${qaResult.answer_audio_url}`}
                  style={{ width: "100%", marginTop: 8 }}
                />
              </div>
            )}
          </section>

          <section className="card">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2>4. Adaptive Quiz</h2>
              <button disabled={!doc} onClick={handleLoadQuiz}>
                Load Quiz
              </button>
            </div>
            {quiz.map((q) => (
              <div className="turn" key={q.question_id}>
                <p>
                  <span className="badge">{q.difficulty}</span>
                  {q.question_text}
                </p>
                {q.options.length > 0 ? (
                  <div className="row">
                    {q.options.map((opt) => (
                      <label key={opt}>
                        <input
                          type="radio"
                          name={q.question_id}
                          value={opt}
                          checked={answers[q.question_id] === opt}
                          onChange={() =>
                            setAnswers((prev) => ({ ...prev, [q.question_id]: opt }))
                          }
                        />{" "}
                        {opt}
                      </label>
                    ))}
                  </div>
                ) : (
                  <input
                    type="text"
                    placeholder="Type your answer..."
                    value={answers[q.question_id] || ""}
                    onChange={(e) =>
                      setAnswers((prev) => ({ ...prev, [q.question_id]: e.target.value }))
                    }
                    style={{ width: "95%" }}
                  />
                )}
                <div style={{ marginTop: 8 }}>
                  <button onClick={() => handleQuizSubmit(q)}>Submit Answer</button>
                </div>
                {feedback[q.question_id] && <p>{feedback[q.question_id]}</p>}
              </div>
            ))}
          </section>
        </div>

        <aside>
          <section className="card">
            <h2>Adaptive Student Profile</h2>
            {profile ? (
              <div>
                <p>
                  <label>
                    Tone:{" "}
                    <select
                      value={profile.tone}
                      onChange={(e) =>
                        setProfile({
                          ...profile,
                          tone: e.target.value as StudentProfile["tone"],
                        })
                      }
                    >
                      <option value="casual">Casual</option>
                      <option value="academic">Academic</option>
                      <option value="storytelling">Storytelling</option>
                      <option value="concise">Concise</option>
                    </select>
                  </label>
                </p>
                <p>
                  <label>
                    Difficulty:{" "}
                    <select
                      value={profile.difficulty}
                      onChange={(e) =>
                        setProfile({
                          ...profile,
                          difficulty: e.target.value as StudentProfile["difficulty"],
                        })
                      }
                    >
                      <option value="beginner">Beginner</option>
                      <option value="intermediate">Intermediate</option>
                      <option value="advanced">Advanced</option>
                    </select>
                  </label>
                </p>
                <p>
                  <label>
                    Speed:{" "}
                    <input
                      type="number"
                      step="0.1"
                      min="0.75"
                      max="1.5"
                      value={profile.speed}
                      onChange={(e) =>
                        setProfile({ ...profile, speed: Number(e.target.value) || 1.0 })
                      }
                    />
                  </label>
                </p>
                <h3>Weak Topics</h3>
                {profile.weak_topics.length === 0 ? (
                  <small>None detected yet</small>
                ) : (
                  profile.weak_topics.map((t) => (
                    <span className="badge" key={t}>
                      {t}
                    </span>
                  ))
                )}
                <h3 style={{ marginTop: 14 }}>Recent Signals</h3>
                <ul>
                  {profile.recent_signals.map((s, i) => (
                    <li key={i}>
                      <small>{s}</small>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <p>Loading profile...</p>
            )}
          </section>
        </aside>
      </div>
    </div>
  );
}
