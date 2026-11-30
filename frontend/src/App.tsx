import { useEffect, useRef, useState } from "react";
import {
  askQuestion,
  DialogueTurn,
  DocumentInfo,
  EpisodeResponse,
  fetchAttempts,
  fetchDocuments,
  fetchEpisodes,
  fetchHealth,
  fetchProfile,
  generateEpisode,
  generateQuiz,
  HealthInfo,
  loadSampleDocument,
  QuizAttempt,
  QuizQuestion,
  resetProfile,
  resolveMediaUrl,
  saveProfile,
  sendVoiceCommand,
  StudentProfile,
  submitQuizAnswer,
  transcribeClip,
  uploadPdf,
} from "./api";

interface SpeechRecognitionInstance {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: (() => void) | null;
  start: () => void;
  stop: () => void;
}

const INDIA_LANGUAGES = [
  { label: "English (India)", bcp47: "en-IN" },
  { label: "Hinglish", bcp47: "en-IN" },
  { label: "Hindi", bcp47: "hi-IN" },
  { label: "Tamil", bcp47: "ta-IN" },
  { label: "Telugu", bcp47: "te-IN" },
  { label: "Bengali", bcp47: "bn-IN" },
  { label: "Marathi", bcp47: "mr-IN" },
];

function getSpeechLocale(language?: string): string {
  const match = INDIA_LANGUAGES.find(
    (l) => l.label.toLowerCase() === (language || "").toLowerCase()
  );
  return match?.bcp47 || "en-IN";
}

export default function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [profile, setProfile] = useState<StudentProfile | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [topic, setTopic] = useState("");
  const [customTopic, setCustomTopic] = useState("");

  const [episodes, setEpisodes] = useState<EpisodeResponse[]>([]);
  const [episode, setEpisode] = useState<EpisodeResponse | null>(null);
  const [speakingTurnIdx, setSpeakingTurnIdx] = useState<number | null>(null);
  const [attempts, setAttempts] = useState<QuizAttempt[]>([]);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [commandText, setCommandText] = useState("");
  const [voiceReply, setVoiceReply] = useState<{
    transcript: string;
    spoken_reply: string;
    reply_audio_url: string;
  } | null>(null);

  const [questionText, setQuestionText] = useState("");
  const [qaResult, setQaResult] = useState<{
    transcript: string;
    answer_text: string;
    answer_audio_url: string;
    citations: string[];
    faithfulness_score?: number | null;
  } | null>(null);

  const [activeMicTarget, setActiveMicTarget] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const speechRef = useRef<SpeechRecognitionInstance | null>(null);
  const liveTranscriptRef = useRef("");
  const chunksRef = useRef<Blob[]>([]);

  const [quiz, setQuiz] = useState<QuizQuestion[]>([]);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [feedback, setFeedback] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [status, setStatus] = useState(
    "Tap 'Try Sample NCERT' or hold the Voice Assistant button to begin by speaking."
  );

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => null);
    fetchProfile().then(setProfile).catch(console.error);
    fetchAttempts().then(setAttempts).catch(() => null);
    fetchDocuments()
      .then((docs) => {
        setDocuments(docs);
        if (docs.length > 0) {
          setDoc(docs[0]);
          setTopic(docs[0].topics[0] || "Overview");
          fetchEpisodes(docs[0].doc_id).then((eps) => {
            setEpisodes(eps);
            if (eps.length > 0) setEpisode(eps[0]);
          });
        }
      })
      .catch(console.error);
  }, []);

  useEffect(() => {
    if (audioRef.current && profile) {
      audioRef.current.playbackRate = profile.speed;
    }
  }, [profile?.speed, episode]);

  function speakBrowserText(text: string, speed = 1.0) {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = getSpeechLocale(profile?.language);
    utter.rate = speed;
    window.speechSynthesis.speak(utter);
  }

  function playBrowserDialogue(turns: DialogueTurn[], speed = 1.0) {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const voices = window.speechSynthesis.getVoices();
    const locale = getSpeechLocale(profile?.language);

    let idx = 0;
    const speakNext = () => {
      if (idx >= turns.length) {
        setSpeakingTurnIdx(null);
        return;
      }
      const current = turns[idx];
      setSpeakingTurnIdx(idx);
      const utter = new SpeechSynthesisUtterance(current.text);
      utter.lang = locale;
      utter.rate = speed;
      utter.pitch = current.speaker === "host_a" ? 1.08 : 0.86;
      if (voices.length >= 2) {
        utter.voice = current.speaker === "host_a" ? voices[0] : voices[1];
      }
      utter.onend = () => {
        idx += 1;
        speakNext();
      };
      utter.onerror = () => setSpeakingTurnIdx(null);
      window.speechSynthesis.speak(utter);
    };
    speakNext();
  }

  function stopBrowserSpeech() {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingTurnIdx(null);
  }

  async function startRecorder(
    target: string,
    onTranscriptUpdate: (text: string) => void,
    onComplete: (blob: Blob, spokenText: string) => Promise<void>
  ) {
    if (activeMicTarget) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      liveTranscriptRef.current = "";

      const SpeechCtor =
        (window as unknown as Record<string, new () => SpeechRecognitionInstance>).SpeechRecognition ||
        (window as unknown as Record<string, new () => SpeechRecognitionInstance>)
          .webkitSpeechRecognition;

      if (SpeechCtor) {
        const sr = new SpeechCtor();
        sr.continuous = true;
        sr.interimResults = true;
        sr.lang = getSpeechLocale(profile?.language);
        sr.onresult = (event) => {
          const parts: string[] = [];
          for (let i = 0; i < event.results.length; i++) {
            parts.push(event.results[i][0].transcript);
          }
          liveTranscriptRef.current = parts.join(" ").trim();
          onTranscriptUpdate(liveTranscriptRef.current);
        };
        sr.onerror = () => null;
        sr.start();
        speechRef.current = sr;
      }

      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      rec.onstop = async () => {
        speechRef.current?.stop();
        speechRef.current = null;
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        stream.getTracks().forEach((t) => t.stop());
        await onComplete(blob, liveTranscriptRef.current);
      };

      recorderRef.current = rec;
      rec.start();
      setActiveMicTarget(target);
      setStatus("Listening... release when done speaking.");
    } catch {
      setStatus("Microphone unavailable — type or use quick buttons below.");
    }
  }

  function stopRecorder() {
    if (!activeMicTarget) return;
    recorderRef.current?.stop();
    setActiveMicTarget(null);
  }

  async function handleLoadSample() {
    setBusy(true);
    setStatus("Loading NCERT Class 10 Science sample chapter...");
    try {
      const sample = await loadSampleDocument();
      setDocuments((prev) => [sample, ...prev]);
      setDoc(sample);
      setTopic(sample.topics[0] || "Overview");
      setEpisodes([]);
      setEpisode(null);
      setStatus(`Loaded ${sample.filename} (${sample.chunk_count} chunks)`);
    } catch (err) {
      setStatus(`Sample load failed: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setStatus(`Uploading and indexing ${file.name}...`);
    try {
      const uploaded = await uploadPdf(file);
      setDocuments((prev) => [uploaded, ...prev]);
      setDoc(uploaded);
      setTopic(uploaded.topics[0] || "Overview");
      setEpisodes([]);
      setEpisode(null);
      setStatus(`Indexed ${uploaded.filename} (${uploaded.chunk_count} chunks)`);
    } catch (err) {
      setStatus(`Upload failed: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  function handleSelectDocument(docId: string) {
    const found = documents.find((d) => d.doc_id === docId) || null;
    setDoc(found);
    if (found) {
      setTopic(found.topics[0] || "Overview");
      fetchEpisodes(found.doc_id).then((eps) => {
        setEpisodes(eps);
        setEpisode(eps[0] || null);
      });
    }
  }

  async function applyVoiceCommandResult(res: Awaited<ReturnType<typeof sendVoiceCommand>>) {
    setVoiceReply({
      transcript: res.transcript,
      spoken_reply: res.spoken_reply,
      reply_audio_url: res.reply_audio_url,
    });
    setProfile(res.updated_profile);

    if (res.document) {
      setDocuments((prev) => [res.document!, ...prev]);
      setDoc(res.document);
      setTopic(res.document.topics[0] || "Overview");
    }
    if (res.episode) {
      setEpisode(res.episode);
      setEpisodes((prev) => [res.episode!, ...prev]);
      if (health?.tts_provider === "mock" || res.episode.audio_url.startsWith("data:audio/wav")) {
        playBrowserDialogue(res.episode.dialogue, res.updated_profile.speed);
      }
    }
    if (res.qa) {
      setQaResult({
        transcript: res.transcript,
        answer_text: res.qa.answer_text,
        answer_audio_url: res.reply_audio_url,
        citations: res.qa.citations,
        faithfulness_score: res.qa.faithfulness_score,
      });
    }
    if (res.quiz) {
      setQuiz(res.quiz);
      setAnswers({});
      setFeedback({});
    }
    if (!res.episode && health?.tts_provider === "mock") {
      speakBrowserText(res.spoken_reply, res.updated_profile.speed);
    }
    setStatus(`Voice action (${res.action}): "${res.transcript}"`);
  }

  async function handleVoiceCommandText(textOverride?: string) {
    const text = (textOverride ?? commandText).trim();
    if (!text) return;
    setBusy(true);
    setStatus(`Running voice command: "${text}"...`);
    try {
      const res = await sendVoiceCommand({
        docId: doc?.doc_id,
        commandText: text,
      });
      await applyVoiceCommandResult(res);
    } catch (err) {
      setStatus(`Voice command error: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleGenerateEpisode() {
    const activeTopic = customTopic.trim() || topic;
    if (!doc || !activeTopic) return;
    setBusy(true);
    setStatus(`Generating two-host Ravens audio lesson on "${activeTopic}"...`);
    try {
      if (profile) await saveProfile(profile);
      const ep = await generateEpisode(doc.doc_id, activeTopic);
      setEpisode(ep);
      setEpisodes((prev) => [ep, ...prev]);
      if (health?.tts_provider === "mock") {
        playBrowserDialogue(ep.dialogue, profile?.speed || 1.0);
      }
      setStatus(`Lesson ready (${ep.dialogue.length} dialogue turns).`);
    } catch (err) {
      setStatus(`Episode error: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleTextAsk() {
    if (!doc || !questionText.trim()) return;
    setBusy(true);
    setStatus("Asking grounded RAG engine...");
    try {
      const res = await askQuestion(doc.doc_id, { questionText });
      setQaResult({
        transcript: res.transcript,
        answer_text: res.qa.answer_text,
        answer_audio_url: res.answer_audio_url,
        citations: res.qa.citations,
        faithfulness_score: res.qa.faithfulness_score,
      });
      setProfile(res.updated_profile);
      if (health?.tts_provider === "mock") {
        speakBrowserText(res.qa.answer_text, res.updated_profile.speed);
      }
      setStatus("Answered! Adaptive profile updated.");
    } catch (err) {
      setStatus(`Q&A error: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleLoadQuiz() {
    const activeTopic = customTopic.trim() || topic;
    if (!doc || !activeTopic) return;
    setBusy(true);
    setStatus(`Generating adaptive quiz for "${activeTopic}"...`);
    try {
      const qs = await generateQuiz(doc.doc_id, activeTopic);
      setQuiz(qs);
      setAnswers({});
      setFeedback({});
      setStatus("Quiz loaded — speak or type your answers below.");
    } catch (err) {
      setStatus(`Quiz error: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleQuizSubmit(q: QuizQuestion, answerOverride?: string) {
    if (!doc) return;
    const ans = (answerOverride ?? answers[q.question_id] ?? "").trim();
    if (!ans) return;
    setBusy(true);
    try {
      const res = await submitQuizAnswer(doc.doc_id, q, ans);
      const fbText = `${res.evaluation.is_correct ? "Correct" : "Needs review"} (${Math.round(
        res.evaluation.score * 100
      )}%): ${res.evaluation.feedback}`;
      setFeedback((prev) => ({
        ...prev,
        [q.question_id]: { ok: res.evaluation.is_correct, text: fbText },
      }));
      setProfile(res.updated_profile);
      fetchAttempts().then(setAttempts).catch(() => null);
      if (health?.tts_provider === "mock") {
        speakBrowserText(res.evaluation.feedback, res.updated_profile.speed);
      }
      setStatus("Quiz evaluated — adaptive profile adjusted for your next lesson.");
    } catch (err) {
      setStatus(`Submit error: ${String(err)}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleSavePreferences() {
    if (!profile) return;
    const updated = await saveProfile(profile);
    setProfile(updated);
    setStatus("Preferences saved.");
  }

  async function handleResetProfile() {
    const reset = await resetProfile();
    setProfile(reset);
    setStatus("Adaptive signals reset to neutral baseline.");
  }

  return (
    <div className="container">
      <header>
        <div>
          <h1>Ravens — Inclusive Voice Study Buddy</h1>
          <div className="status-bar">{status}</div>
        </div>
        <div className="row">
          {health && (
            <>
              <span className={`badge ${health.mock_ai ? "warn" : "ok"}`}>
                {health.mock_ai ? "Zero-Key Local RAG" : "OpenAI RAG + Eval"}
              </span>
              <span className="badge">
                Voices: {health.tts_provider === "mock" ? "Browser TTS" : health.tts_provider}
              </span>
            </>
          )}
        </div>
      </header>

      <section className="voice-hero">
        <h2>Speak to Ravens (Voice-First Control)</h2>
        <p>
          Hold the microphone and say things like:{" "}
          <em>"Load sample NCERT"</em>, <em>"Teach me Calvin cycle in Hinglish"</em>,{" "}
          <em>"Quiz me on photosynthesis"</em>, or ask any textbook question.
        </p>
        <div className="row">
          <button
            className={`voice-primary ${activeMicTarget === "command" ? "ptt-active" : ""}`}
            disabled={busy}
            onMouseDown={() =>
              startRecorder(
                "command",
                (txt) => setCommandText(txt),
                async (blob, spoken) => {
                  setBusy(true);
                  try {
                    const res = await sendVoiceCommand({
                      docId: doc?.doc_id,
                      audioBlob: blob,
                      commandText: spoken || commandText || undefined,
                    });
                    await applyVoiceCommandResult(res);
                  } catch (err) {
                    setStatus(`Voice command error: ${String(err)}`);
                  } finally {
                    setBusy(false);
                  }
                }
              )
            }
            onMouseUp={stopRecorder}
            onTouchStart={() =>
              startRecorder(
                "command",
                (txt) => setCommandText(txt),
                async (blob, spoken) => {
                  setBusy(true);
                  try {
                    const res = await sendVoiceCommand({
                      docId: doc?.doc_id,
                      audioBlob: blob,
                      commandText: spoken || commandText || undefined,
                    });
                    await applyVoiceCommandResult(res);
                  } finally {
                    setBusy(false);
                  }
                }
              )
            }
            onTouchEnd={stopRecorder}
          >
            {activeMicTarget === "command" ? "Listening — Release" : "Hold to Speak Command"}
          </button>

          <input
            type="text"
            placeholder="Or test a voice command here..."
            value={commandText}
            onChange={(e) => setCommandText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") handleVoiceCommandText();
            }}
            style={{ flex: 1, minWidth: 220 }}
          />
          <button disabled={busy || !commandText.trim()} onClick={() => handleVoiceCommandText()}>
            Run
          </button>
          <button
            className="secondary"
            disabled={busy}
            onClick={() => handleVoiceCommandText("Teach me Calvin cycle in Hinglish")}
          >
            Demo: Hinglish Lesson
          </button>
        </div>

        {voiceReply && (
          <div className="turn host-a" style={{ marginTop: 12, marginBottom: 0 }}>
            <strong>Heard:</strong> "{voiceReply.transcript}" → {voiceReply.spoken_reply}
            {health?.tts_provider !== "mock" && (
              <audio
                controls
                autoPlay
                src={resolveMediaUrl(voiceReply.reply_audio_url)}
                style={{ width: "100%", marginTop: 8 }}
              />
            )}
          </div>
        )}
      </section>

      <div className="grid">
        <div>
          <section className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h2 style={{ margin: 0 }}>1. Textbook PDF & Topic</h2>
              <button className="secondary" disabled={busy} onClick={handleLoadSample}>
                Try Sample NCERT Chapter
              </button>
            </div>
            <div className="row" style={{ marginBottom: 10 }}>
              <input type="file" accept="application/pdf" onChange={handleFileUpload} disabled={busy} />
              {documents.length > 0 && (
                <select
                  value={doc?.doc_id || ""}
                  onChange={(e) => handleSelectDocument(e.target.value)}
                >
                  {documents.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.filename} ({d.chunk_count} chunks)
                    </option>
                  ))}
                </select>
              )}
            </div>

            {doc && (
              <div className="row">
                <select value={topic} onChange={(e) => setTopic(e.target.value)}>
                  {doc.topics.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                <input
                  type="text"
                  placeholder="Or enter custom topic..."
                  value={customTopic}
                  onChange={(e) => setCustomTopic(e.target.value)}
                  style={{ flex: 1 }}
                />
                <button disabled={!doc || busy} onClick={handleGenerateEpisode}>
                  Generate Two-Host Lesson
                </button>
              </div>
            )}
          </section>

          {episode && (
            <section className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
                <h2 style={{ margin: 0 }}>2. Two-Host Audio Lesson: {episode.topic}</h2>
                <div className="row">
                  <button
                    className="secondary"
                    onClick={() =>
                      playBrowserDialogue(episode.dialogue, profile?.speed || 1.0)
                    }
                  >
                    Speak (Browser Two-Voice)
                  </button>
                  {speakingTurnIdx !== null && (
                    <button className="secondary" onClick={stopBrowserSpeech}>
                      Stop
                    </button>
                  )}
                  {episodes.length > 1 && (
                    <select
                      value={episode.episode_id}
                      onChange={(e) => {
                        const found = episodes.find((ep) => ep.episode_id === e.target.value);
                        if (found) setEpisode(found);
                      }}
                    >
                      {episodes.map((ep) => (
                        <option key={ep.episode_id} value={ep.episode_id}>
                          {ep.topic} ({ep.episode_id})
                        </option>
                      ))}
                    </select>
                  )}
                </div>
              </div>

              <audio
                ref={audioRef}
                controls
                src={resolveMediaUrl(episode.audio_url)}
                style={{ width: "100%" }}
              />

              <div style={{ marginTop: 12 }}>
                {episode.dialogue.map((turn, idx) => (
                  <div
                    className={`turn ${turn.speaker === "host_a" ? "host-a" : "host-b"} ${
                      speakingTurnIdx === idx ? "speaking" : ""
                    }`}
                    key={idx}
                  >
                    <span className={`badge ${turn.speaker === "host_a" ? "host-a" : "host-b"}`}>
                      {turn.speaker === "host_a" ? "Host A (Teacher)" : "Host B (Learner)"}
                    </span>
                    <span>{turn.text}</span>
                    {turn.source_chunk_ids.length > 0 && (
                      <span className="cite">Sources: {turn.source_chunk_ids.join(", ")}</span>
                    )}
                  </div>
                ))}
              </div>
            </section>
          )}

          <section className="card">
            <h2>3. Push-to-Talk Voice Q&A</h2>
            <div className="row">
              <button
                disabled={!doc || busy}
                className={activeMicTarget === "qa" ? "ptt-active" : ""}
                onMouseDown={() =>
                  startRecorder(
                    "qa",
                    (txt) => setQuestionText(txt),
                    async (blob, spoken) => {
                      if (!doc) return;
                      setBusy(true);
                      setStatus("Transcribing & retrieving grounded answer...");
                      try {
                        const res = await askQuestion(doc.doc_id, {
                          audioBlob: blob,
                          questionText: spoken || questionText || undefined,
                        });
                        setQaResult({
                          transcript: res.transcript,
                          answer_text: res.qa.answer_text,
                          answer_audio_url: res.answer_audio_url,
                          citations: res.qa.citations,
                          faithfulness_score: res.qa.faithfulness_score,
                        });
                        setProfile(res.updated_profile);
                        if (health?.tts_provider === "mock") {
                          speakBrowserText(res.qa.answer_text, res.updated_profile.speed);
                        }
                        setStatus("Answered! Adaptive profile updated from voice Q&A.");
                      } catch (err) {
                        setStatus(`Q&A error: ${String(err)}`);
                      } finally {
                        setBusy(false);
                      }
                    }
                  )
                }
                onMouseUp={stopRecorder}
                onTouchStart={() =>
                  startRecorder(
                    "qa",
                    (txt) => setQuestionText(txt),
                    async (blob, spoken) => {
                      if (!doc) return;
                      setBusy(true);
                      try {
                        const res = await askQuestion(doc.doc_id, {
                          audioBlob: blob,
                          questionText: spoken || questionText || undefined,
                        });
                        setQaResult({
                          transcript: res.transcript,
                          answer_text: res.qa.answer_text,
                          answer_audio_url: res.answer_audio_url,
                          citations: res.qa.citations,
                          faithfulness_score: res.qa.faithfulness_score,
                        });
                        setProfile(res.updated_profile);
                      } finally {
                        setBusy(false);
                      }
                    }
                  )
                }
                onTouchEnd={stopRecorder}
              >
                {activeMicTarget === "qa" ? "Listening — Release" : "Hold to Ask Doubt"}
              </button>
              <input
                type="text"
                placeholder="Or type a question and press Enter..."
                value={questionText}
                onChange={(e) => setQuestionText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleTextAsk();
                }}
                style={{ flex: 1 }}
              />
              <button disabled={!doc || !questionText.trim() || busy} onClick={handleTextAsk}>
                Ask
              </button>
            </div>
            {qaResult && (
              <div className="turn host-b" style={{ marginTop: 12 }}>
                <p style={{ margin: "0 0 6px 0" }}>
                  <strong>You asked:</strong> {qaResult.transcript}
                </p>
                <p style={{ margin: "0 0 8px 0" }}>{qaResult.answer_text}</p>
                <div className="row" style={{ marginBottom: 8 }}>
                  <span className="cite" style={{ margin: 0 }}>
                    Citations: {qaResult.citations.join(", ") || "None"}
                  </span>
                  {qaResult.faithfulness_score != null && (
                    <span className="badge ok">
                      Groundedness: {Math.round(qaResult.faithfulness_score * 100)}%
                    </span>
                  )}
                </div>
                {health?.tts_provider !== "mock" && (
                  <audio
                    controls
                    autoPlay
                    src={resolveMediaUrl(qaResult.answer_audio_url)}
                    style={{ width: "100%" }}
                  />
                )}
              </div>
            )}
          </section>

          <section className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h2 style={{ margin: 0 }}>4. Voice-First Adaptive Quiz</h2>
              <button disabled={!doc || busy} onClick={handleLoadQuiz}>
                Load Adaptive Quiz
              </button>
            </div>
            {quiz.length === 0 ? (
              <small style={{ color: "#94a3b8" }}>
                Load a quiz and speak your answer with Push-to-Talk to update your mastery profile.
              </small>
            ) : (
              quiz.map((q) => (
                <div className="turn" key={q.question_id}>
                  <p style={{ marginTop: 0 }}>
                    <span className="badge">{q.difficulty}</span>
                    <span className="badge">{q.topic}</span>
                    {q.question_text}
                  </p>
                  {q.options.length > 0 ? (
                    <div className="row" style={{ marginBottom: 8 }}>
                      {q.options.map((opt) => (
                        <label key={opt} style={{ cursor: "pointer" }}>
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
                      placeholder="Speak or type your answer..."
                      value={answers[q.question_id] || ""}
                      onChange={(e) =>
                        setAnswers((prev) => ({ ...prev, [q.question_id]: e.target.value }))
                      }
                      style={{ width: "100%", marginBottom: 8 }}
                    />
                  )}
                  <div className="row">
                    <button
                      className={activeMicTarget === `quiz_${q.question_id}` ? "ptt-active" : "secondary"}
                      disabled={busy}
                      onMouseDown={() =>
                        startRecorder(
                          `quiz_${q.question_id}`,
                          (txt) => setAnswers((prev) => ({ ...prev, [q.question_id]: txt })),
                          async (blob, spoken) => {
                            const { transcript } = await transcribeClip({
                              audioBlob: blob,
                              fallbackText: spoken || answers[q.question_id],
                            });
                            setAnswers((prev) => ({ ...prev, [q.question_id]: transcript }));
                            await handleQuizSubmit(q, transcript);
                          }
                        )
                      }
                      onMouseUp={stopRecorder}
                    >
                      {activeMicTarget === `quiz_${q.question_id}`
                        ? "Listening — Release to Submit"
                        : "Hold to Speak Answer"}
                    </button>
                    <button
                      disabled={busy || !(answers[q.question_id] || "").trim()}
                      onClick={() => handleQuizSubmit(q)}
                    >
                      Submit Answer
                    </button>
                  </div>
                  {feedback[q.question_id] && (
                    <p style={{ marginBottom: 0 }}>
                      <span className={`badge ${feedback[q.question_id].ok ? "ok" : "warn"}`}>
                        {feedback[q.question_id].ok ? "Mastered" : "Reinforce"}
                      </span>
                      {feedback[q.question_id].text}
                    </p>
                  )}
                </div>
              ))
            )}
          </section>
        </div>

        <aside>
          <section className="card">
            <h2>Adaptive Student Profile</h2>
            {profile ? (
              <div>
                <div className="field-grid">
                  <label className="field">
                    Language (India)
                    <select
                      value={profile.language}
                      onChange={(e) => setProfile({ ...profile, language: e.target.value })}
                    >
                      {INDIA_LANGUAGES.map((l) => (
                        <option key={l.label} value={l.label}>
                          {l.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    Tone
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
                  <label className="field">
                    Difficulty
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
                  <label className="field">
                    Speed ({profile.speed}x)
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
                </div>

                <div className="row" style={{ marginTop: 12 }}>
                  <button onClick={handleSavePreferences}>Save Preferences</button>
                  <button className="secondary" onClick={handleResetProfile}>
                    Reset Signals
                  </button>
                </div>

                <h3>Focus / Weak Topics</h3>
                {profile.weak_topics.length === 0 ? (
                  <small style={{ color: "#94a3b8" }}>None flagged — baseline balanced mode.</small>
                ) : (
                  <div>
                    {profile.weak_topics.map((t) => (
                      <span className="badge warn" key={t} style={{ marginBottom: 4 }}>
                        {t}
                      </span>
                    ))}
                  </div>
                )}

                <h3>Recent Adaptive Signals</h3>
                {profile.recent_signals.length === 0 ? (
                  <small style={{ color: "#94a3b8" }}>No learning signals yet.</small>
                ) : (
                  <ul className="compact">
                    {profile.recent_signals.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ul>
                )}

                <h3>Recent Quiz Checks</h3>
                {attempts.length === 0 ? (
                  <small style={{ color: "#94a3b8" }}>No quiz attempts yet.</small>
                ) : (
                  <ul className="compact">
                    {attempts.slice(0, 5).map((a) => (
                      <li key={a.id}>
                        {a.topic}: {Math.round(a.score * 100)}%{" "}
                        {a.is_correct ? "(Pass)" : "(Review)"}
                      </li>
                    ))}
                  </ul>
                )}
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
