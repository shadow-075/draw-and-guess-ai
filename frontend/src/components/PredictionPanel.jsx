import { percent, seconds, titleCase } from "../lib/format.js";

export default function PredictionPanel({ server, prediction, error, phase, elapsedMs, strokeCount, threshold }) {
  const top = prediction?.top5?.[0];

  let body;
  if (server.status === "offline" || server.status === "no_model") {
    body = <p className="note warn">{server.message}</p>;
  } else if (!top) {
    body = (
      <p className="note">
        {phase === "ready" ? "Start drawing and I'll start guessing." : "Keep going, I need a little more ink."}
      </p>
    );
  } else {
    body = (
      <>
        <div className="best">
          <span className="best-label">{titleCase(top.label)}</span>
          <span className="best-conf">{percent(top.confidence)}</span>
        </div>
        <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={100}
             aria-valuenow={Math.round(top.confidence * 100)} aria-label="Confidence">
          <div className="meter-fill" style={{ width: `${top.confidence * 100}%` }} />
          <div className="meter-notch" style={{ left: `${threshold * 100}%` }} title="Confidence needed to declare a guess" />
        </div>
        <ol className="top5">
          {prediction.top5.map((p) => (
            <li key={p.label}>
              <span className="t5-name">{titleCase(p.label)}</span>
              <span className="t5-bar"><span style={{ width: `${p.confidence * 100}%` }} /></span>
              <span className="t5-pct">{percent(p.confidence)}</span>
            </li>
          ))}
        </ol>
      </>
    );
  }

  return (
    <section className="card panel" aria-live="polite">
      <div className="readouts">
        <div><span className="ro-value">{seconds(elapsedMs)}</span><span className="ro-label">Time</span></div>
        <div><span className="ro-value">{strokeCount}</span><span className="ro-label">Strokes</span></div>
        {prediction && <div><span className="ro-value">{Math.round(prediction.latencyMs)} ms</span><span className="ro-label">Model time</span></div>}
      </div>
      <h2>My best guess</h2>
      {body}
      {error && <p className="note warn">{error}</p>}
    </section>
  );
}
