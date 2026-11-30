export const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export interface HealthInfo {
  status: string;
  mock_ai: boolean;
  tts_provider: string;
  stt_provider: string;
}

export interface StudentProfile {
  student_id: string;
  language: string;
  tone: "casual" | "academic" | "storytelling" | "concise";
  speed: number;
  difficulty: "beginner" | "intermediate" | "advanced";
  weak_topics: string[];
  recent_signals: string[];
}

export interface DocumentInfo {
  doc_id: string;
  filename: string;
  chunk_count: number;
  topics: string[];
  status: string;
}

export interface DialogueTurn {
  speaker: "host_a" | "host_b";
  text: string;
  source_chunk_ids: string[];
}

export interface EpisodeResponse {
  episode_id: string;
  doc_id: string;
  topic: string;
  audio_url: string;
  dialogue: DialogueTurn[];
  profile_used?: StudentProfile;
}

export interface QuizQuestion {
  question_id: string;
  topic: string;
  question_text: string;
  options: string[];
  difficulty: "beginner" | "intermediate" | "advanced";
  context_chunk_ids: string[];
}

export interface QuizAttempt {
  id: number;
  doc_id: string;
  question_id: string;
  topic: string;
  is_correct: boolean;
  score: number;
  weak_concepts: string[];
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function uploadPdf(file: File): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/api/documents/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch(`${API_BASE}/api/documents`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchProfile(studentId = "demo-student"): Promise<StudentProfile> {
  const res = await fetch(`${API_BASE}/api/profile/${studentId}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function saveProfile(profile: StudentProfile): Promise<StudentProfile> {
  const res = await fetch(`${API_BASE}/api/profile`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function resetProfile(studentId = "demo-student"): Promise<StudentProfile> {
  const res = await fetch(`${API_BASE}/api/profile/reset/${studentId}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function generateEpisode(
  docId: string,
  topic: string,
  studentId = "demo-student"
): Promise<EpisodeResponse> {
  const res = await fetch(`${API_BASE}/api/episodes/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ doc_id: docId, topic, student_id: studentId }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchEpisodes(
  docId?: string,
  studentId = "demo-student"
): Promise<EpisodeResponse[]> {
  const params = new URLSearchParams({ student_id: studentId });
  if (docId) params.set("doc_id", docId);
  const res = await fetch(`${API_BASE}/api/episodes?${params.toString()}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function askQuestion(
  docId: string,
  opts: { audioBlob?: Blob; questionText?: string; studentId?: string }
) {
  const form = new FormData();
  form.append("doc_id", docId);
  form.append("student_id", opts.studentId || "demo-student");
  if (opts.questionText) form.append("question_text", opts.questionText);
  if (opts.audioBlob) form.append("audio", opts.audioBlob, "question.webm");

  const res = await fetch(`${API_BASE}/api/ask`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function generateQuiz(
  docId: string,
  topic: string,
  studentId = "demo-student"
): Promise<QuizQuestion[]> {
  const res = await fetch(`${API_BASE}/api/quiz/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ doc_id: docId, topic, student_id: studentId, num_questions: 2 }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function submitQuizAnswer(
  docId: string,
  question: QuizQuestion,
  studentAnswer: string,
  studentId = "demo-student"
) {
  const res = await fetch(`${API_BASE}/api/quiz/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      doc_id: docId,
      student_id: studentId,
      question,
      student_answer: studentAnswer,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchAttempts(studentId = "demo-student"): Promise<QuizAttempt[]> {
  const res = await fetch(`${API_BASE}/api/attempts/${studentId}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
