// Round evaluation + session statistics (pure functions).
import { OTHER } from "./constants.js";

/**
 * history : [{t, label, confidence, strokes, ink}]  one entry per AI observation
 * declared: {label, confidence, t} | null            the guess the AI announced
 * target  : the class the user says they drew (or OTHER)
 *
 * "Completion" here = ink at that moment / ink in the drawing when the round ended.
 * The app never knows what the user *intended* to draw, so this is relative to the
 * drawing as it stood at the end of the round, not to some imagined final picture.
 */
export function computeRoundResult({ history, declared, target, finalInk, finalStrokes, durationMs }) {
  const inVocabulary = target !== OTHER;
  const firstCorrect = inVocabulary ? history.find((h) => h.label === target) ?? null : null;
  const success = Boolean(declared) && inVocabulary && declared.label === target;
  return {
    at: Date.now(),
    target,
    inVocabulary,
    declaredLabel: declared?.label ?? null,
    declaredConfidence: declared?.confidence ?? null,
    declaredAtMs: declared?.t ?? null,
    success,
    firstCorrectMs: firstCorrect ? firstCorrect.t : null,
    firstCorrectStrokes: firstCorrect ? firstCorrect.strokes : null,
    completionAtFirstCorrect:
      firstCorrect && finalInk > 0 ? Math.min(1, firstCorrect.ink / finalInk) : null,
    totalStrokes: finalStrokes,
    durationMs,
  };
}

const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

export function summarize(rounds) {
  const wins = rounds.filter((r) => r.success);
  return {
    totalRounds: rounds.length,
    correctGuesses: wins.length,
    avgGuessSeconds: mean(wins.map((r) => r.declaredAtMs / 1000)),
    avgCompletion: mean(wins.map((r) => r.completionAtFirstCorrect).filter((v) => v !== null)),
  };
}

const KEY = "draw-and-guess-ai/rounds/v1";
export function loadRounds() {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}
export function saveRounds(rounds) {
  try {
    localStorage.setItem(KEY, JSON.stringify(rounds.slice(-500)));
  } catch {
    /* storage may be unavailable (private mode); stats then live in memory only */
  }
}
