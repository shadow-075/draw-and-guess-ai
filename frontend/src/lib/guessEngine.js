// Pure, framework-free guessing rule (unit-tested; mirrored in evaluation/early_guess.py).
//
// The AI "declares" a guess when the SAME label has confidence >= threshold on
// `stableTicks` consecutive observations. This avoids announcing a lucky spike
// (e.g. "Bicycle 71%" for a single frame that flips to "Wheel" a moment later).
//
// IMPORTANT: a declared guess is a model claim, not a verified correct answer.
// Correctness is only decided after the round, once the user tells us what they drew.

export function initialEngineState() {
  return { lastLabel: null, run: 0, declared: null };
}

/** obs = { label, confidence, t }  (t = ms since the first stroke). Returns { state, justDeclared }. */
export function observe(state, obs, cfg) {
  if (state.declared) return { state, justDeclared: false }; // first declaration wins
  let { lastLabel, run } = state;
  if (obs.confidence >= cfg.confidenceThreshold) {
    run = obs.label === lastLabel ? run + 1 : 1;
    lastLabel = obs.label;
  } else {
    run = 0;
    lastLabel = null;
  }
  if (run >= cfg.stableTicks) {
    const declared = { label: obs.label, confidence: obs.confidence, t: obs.t };
    return { state: { lastLabel, run, declared }, justDeclared: true };
  }
  return { state: { lastLabel, run, declared: null }, justDeclared: false };
}
