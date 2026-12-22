export interface Phrase {
  id: string;
  text: string;
  aliases: string[];
  motion: string;
  verified: boolean;
}
export interface MotionClip {
  id: string;
  points: [number, number][][];
  has_hands: [boolean, boolean];
  nose_height: number;
  duration_ms: number;
  dimensions: 2;
  source_sample: string;
  verified: boolean;
}
export interface RuntimeStatus {
  transcription?: string;
  transcription_error?: string;
  sign: string;
  speech: string;
  sign_error: string;
  speech_error: string;
}
export interface Bootstrap {
  token: string;
  status: RuntimeStatus;
  words: string[];
  phrases: Phrase[];
  avatar_verified: boolean;
  lessons: Lesson[];
  reference: StudyReference;
  research_mode: boolean;
}
export interface Recognition {
  rejection_reason?: string | null;
  quality?: {
    sampled_steps: number;
    shoulders_visible_steps: number;
    left_hand_steps: number;
    right_hand_steps: number;
    minimum_score: number;
    minimum_margin: number;
    minimum_hand_steps: number;
    model_evaluated: boolean;
    supported_score?: number | null;
    minimum_supported_score?: number | null;
  } | null;
  word: string | null;
  score: number;
  message: string;
  candidates: { word: string; score: number }[];
  detected_frames: number;
  elapsed_ms: number;
  candidate_id?: string | null;
}

export interface Lesson {
  entry?: ReferenceEntry | null;
  crop?: [number, number, number, number] | null;
  id: string;
  word: string;
  category: string;
  pdf_page: number;
  printed_page: number;
  reference_heading: string;
  expert_verified: boolean;
}
export interface ReferenceEntry {
  title: string;
  panels: {
    label: string;
    crop: [number, number, number, number];
    native_width: number;
    notes: { label: string; description: string }[];
  }[];
}
export interface StudyReference {
  title: string;
  url: string;
  catalog_url: string;
  pdf_url: string;
  rights: string;
  available: boolean;
}
export interface Tracking {
  packet_id?: string;
  hands: { side: string; landmarks: [number, number, number][] }[];
  elapsed_ms: number;
}
export interface PracticeFeedback {
  target: string;
  outcome: "matched" | "different" | "uncertain" | "visibility";
  message: string;
  recognition: Recognition;
}
