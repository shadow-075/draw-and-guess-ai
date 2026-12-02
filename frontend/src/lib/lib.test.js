import test from "node:test";
import assert from "node:assert/strict";
import { initialEngineState, observe } from "./guessEngine.js";
import { computeRoundResult, summarize } from "./stats.js";

const cfg = { confidenceThreshold: 0.6, stableTicks: 2 };
const feed = (seq) => {
  let s = initialEngineState();
  const events = [];
  seq.forEach(([label, confidence], i) => {
    const r = observe(s, { label, confidence, t: i * 500 }, cfg);
    s = r.state;
    events.push(r.justDeclared);
  });
  return { s, events };
};

test("does not declare on a single confident frame", () => {
  assert.equal(feed([["cat", 0.9]]).s.declared, null);
});
test("declares after N consecutive confident identical frames", () => {
  const { s, events } = feed([["cat", 0.3], ["cat", 0.7], ["cat", 0.8]]);
  assert.equal(s.declared.label, "cat");
  assert.equal(s.declared.t, 1000);
  assert.deepEqual(events, [false, false, true]);
});
test("a label flip or a confidence dip resets the run", () => {
  assert.equal(feed([["cat", 0.9], ["dog", 0.9], ["cat", 0.9]]).s.declared, null);
  assert.equal(feed([["cat", 0.9], ["cat", 0.4], ["cat", 0.9]]).s.declared, null);
});
test("first declaration is kept", () => {
  const { s } = feed([["cat", 0.9], ["cat", 0.9], ["dog", 0.99], ["dog", 0.99]]);
  assert.equal(s.declared.label, "cat");
});

const history = [
  { t: 500, label: "sun", confidence: 0.3, strokes: 1, ink: 0.2 },
  { t: 1000, label: "star", confidence: 0.5, strokes: 2, ink: 0.5 },
  { t: 1500, label: "star", confidence: 0.8, strokes: 3, ink: 0.9 },
];
test("round result: AI guessed right, first-correct precedes declaration", () => {
  const r = computeRoundResult({ history, declared: { label: "star", confidence: 0.8, t: 1500 },
    target: "star", finalInk: 1.0, finalStrokes: 3, durationMs: 1500 });
  assert.equal(r.success, true);
  assert.equal(r.firstCorrectMs, 1000);
  assert.equal(r.completionAtFirstCorrect, 0.5);
  assert.equal(r.firstCorrectStrokes, 2);
});
test("declared but wrong => not a success; correct class may still have been seen", () => {
  const r = computeRoundResult({ history, declared: { label: "sun", confidence: 0.9, t: 500 },
    target: "star", finalInk: 1, finalStrokes: 3, durationMs: 1500 });
  assert.equal(r.success, false);
  assert.equal(r.firstCorrectMs, 1000);
});
test("target outside vocabulary can never be a success", () => {
  const r = computeRoundResult({ history, declared: { label: "star", confidence: 0.9, t: 1500 },
    target: "__other__", finalInk: 1, finalStrokes: 3, durationMs: 1500 });
  assert.equal(r.success, false);
  assert.equal(r.firstCorrectMs, null);
});
test("summary averages only successful rounds", () => {
  const s = summarize([
    { success: true, declaredAtMs: 2000, completionAtFirstCorrect: 0.4 },
    { success: true, declaredAtMs: 4000, completionAtFirstCorrect: 0.8 },
    { success: false, declaredAtMs: null, completionAtFirstCorrect: null },
  ]);
  assert.equal(s.totalRounds, 3);
  assert.equal(s.correctGuesses, 2);
  assert.equal(s.avgGuessSeconds, 3);
  assert.ok(Math.abs(s.avgCompletion - 0.6) < 1e-9);
});
