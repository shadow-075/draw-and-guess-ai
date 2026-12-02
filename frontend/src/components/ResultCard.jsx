import { useState } from "react";
import { OTHER } from "../config.js";
import { percent, seconds, titleCase } from "../lib/format.js";

function Row({ k, v }) {
  return (<><dt>{k}</dt><dd>{v}</dd></>);
}

export default function ResultCard({ phase, declared, finished, result, classes, onSubmit, onSkip }) {
  const [target, setTarget] = useState("");
  const lastTop = finished?.history?.[finished.history.length - 1];

  let banner = null;
  if (declared) {
    banner = (
      <p className="banner good">
        I guessed it! I recognized {titleCase(declared.label)} in {(declared.t / 1000).toFixed(1)} seconds!
      </p>
    );
  } else if (phase === "finished") {
    banner = (
      <p className="banner soft">
        Hmm, I couldn't guess that one.
        {lastTop ? ` My best guess was ${titleCase(lastTop.label)} (${percent(lastTop.confidence)}), which wasn't confident enough.` : " I didn't see enough ink to guess."}
      </p>
    );
  }

  let verdict = "";
  if (result) {
    if (result.success) verdict = "The AI guessed it";
    else if (!result.inVocabulary) verdict = "Outside the AI's list, so it could not be right";
    else if (result.declaredLabel) verdict = `The AI guessed ${titleCase(result.declaredLabel)}, which was wrong`;
    else verdict = "The AI made no guess";
  }

  return (
    <section className="card result">
      {banner}
      {declared && phase !== "finished" && (
        <p className="note">I'm not sure yet whether that's right. Press "I'm finished" and tell me what you drew.</p>
      )}

      {phase === "finished" && !result && (
        <div className="confirm">
          <label htmlFor="target">What were you drawing? This is how we check the AI's guess.</label>
          <div className="confirm-row">
            <select id="target" value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="" disabled>Choose an object…</option>
              {classes.map((c) => (<option key={c} value={c}>{titleCase(c)}</option>))}
              <option value={OTHER}>Something else (not in this list)</option>
            </select>
            <button className="btn primary" disabled={!target} onClick={() => onSubmit(target)}>Check result</button>
          </div>
          <button className="link" onClick={onSkip}>Skip, don't record this round</button>
        </div>
      )}

      {result && (
        <>
          <h2>{verdict}</h2>
          <dl className="facts">
            <Row k="You drew" v={result.inVocabulary ? titleCase(result.target) : "Something else"} />
            <Row k="AI's declared guess" v={result.declaredLabel
              ? `${titleCase(result.declaredLabel)} at ${seconds(result.declaredAtMs)}` : "None"} />
            <Row k="First correct prediction" v={result.firstCorrectMs !== null
              ? `${seconds(result.firstCorrectMs)} (top guess, any confidence)` : "The AI never had it as its top guess"} />
            <Row k="Completion at that moment" v={result.completionAtFirstCorrect !== null
              ? `${percent(result.completionAtFirstCorrect)} of the ink in your final drawing` : "Not available"} />
            <Row k="Strokes needed" v={result.firstCorrectStrokes !== null
              ? `${result.firstCorrectStrokes} of ${result.totalStrokes}` : `${result.totalStrokes} drawn`} />
            <Row k="AI succeeded" v={result.success ? "Yes" : "No"} />
          </dl>
        </>
      )}
    </section>
  );
}
