import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DrawingCanvas from "./components/DrawingCanvas.jsx";
import PredictionPanel from "./components/PredictionPanel.jsx";
import ResultCard from "./components/ResultCard.jsx";
import StatsBar from "./components/StatsBar.jsx";
import { fetchClasses, fetchHealth, predictStrokes } from "./api.js";
import { API_URL, DEFAULTS } from "./config.js";
import { initialEngineState, observe } from "./lib/guessEngine.js";
import { computeRoundResult, loadRounds, saveRounds, summarize } from "./lib/stats.js";

/*
 * Round lifecycle:  ready --(first stroke)--> drawing --(AI declares | "I'm finished")--> finished
 *
 * While `drawing`, every DEFAULTS.tickMs the app takes a snapshot of the strokes:
 *   - unchanged since last tick -> reuse the previous prediction (no request)
 *   - changed                   -> POST the strokes to FastAPI (never more than one request in flight)
 * Each prediction is fed to the guess engine ("same label, confidence >= threshold, N times in a row").
 * The offline evaluation (evaluation/early_guess.py) replays recorded drawings with the SAME loop.
 */
export default function App() {
  const canvasRef = useRef(null);
  const [phase, setPhase] = useState("ready"); // ready | drawing | finished
  const phaseRef = useRef("ready");
  const goto = (p) => { phaseRef.current = p; setPhase(p); };

  const [elapsed, setElapsed] = useState(0);
  const [strokeInfo, setStrokeInfo] = useState({ count: 0, ink: 0 });
  const [prediction, setPrediction] = useState(null);
  const [declared, setDeclared] = useState(null);
  const [finished, setFinished] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [roundNo, setRoundNo] = useState(0);
  const [rounds, setRounds] = useState(loadRounds);
  const [cfg, setCfg] = useState(DEFAULTS);
  const [stopOnGuess, setStopOnGuess] = useState(true);
  const [server, setServer] = useState({ status: "checking", classes: [], message: "" });

  const cfgRef = useRef(cfg); cfgRef.current = cfg;
  const stopRef = useRef(stopOnGuess); stopRef.current = stopOnGuess;
  const startRef = useRef(0);
  const historyRef = useRef([]);
  const engineRef = useRef(initialEngineState());
  const cacheRef = useRef({ sig: null, pred: null });
  const inFlightRef = useRef(false);
  const roundIdRef = useRef(0);

  // ---- backend status -------------------------------------------------
  const connect = useCallback(async () => {
    setServer({ status: "checking", classes: [], message: "" });
    try {
      const h = await fetchHealth();
      if (!h.model_loaded) {
        setServer({ status: "no_model", classes: [],
          message: `The server is running but has no model. ${h.error ?? ""} Train one first (see README).` });
        return;
      }
      const classes = await fetchClasses();
      setServer({ status: "ready", classes: [...classes].sort(), arch: h.model, message: "" });
    } catch (e) {
      setServer({ status: "offline", classes: [], message: e.message });
    }
  }, []);
  useEffect(() => { connect(); }, [connect]);

  // ---- round control --------------------------------------------------
  const finishRound = useCallback((declaredArg) => {
    if (phaseRef.current !== "drawing") return;
    const snap = canvasRef.current.getSnapshot();
    const dur = performance.now() - startRef.current;
    roundIdRef.current += 1; // ignore any response still in flight
    goto("finished");
    setElapsed(dur);
    setFinished({ history: [...historyRef.current], declared: declaredArg ?? engineRef.current.declared,
                  finalInk: snap.ink, finalStrokes: snap.count, durationMs: dur });
  }, []);

  const resetRound = useCallback(() => {
    roundIdRef.current += 1;
    historyRef.current = [];
    engineRef.current = initialEngineState();
    cacheRef.current = { sig: null, pred: null };
    canvasRef.current?.clear();
    goto("ready");
    setElapsed(0); setPrediction(null); setDeclared(null);
    setFinished(null); setResult(null); setError(null);
    setRoundNo((n) => n + 1);
  }, []);

  const onStrokeStart = () => {
    if (phaseRef.current === "ready") { startRef.current = performance.now(); goto("drawing"); }
  };
  const onCanvasChange = (info) => {
    setStrokeInfo(info);
    if (info.count === 0 && phaseRef.current === "drawing") setPrediction(null);
  };

  // ---- the live loop: timer + periodic prediction ------------------------
  useEffect(() => {
    if (phase !== "drawing") return undefined;
    const clock = setInterval(() => setElapsed(performance.now() - startRef.current), 100);

    const tick = async () => {
      const snap = canvasRef.current?.getSnapshot();
      if (!snap || snap.count === 0 || snap.ink < cfgRef.current.minInk) return;
      const t = performance.now() - startRef.current; // the drawing time this observation describes
      let pred;
      if (cacheRef.current.sig === snap.signature) {
        pred = cacheRef.current.pred; // user paused: same drawing, same answer, no request
      } else {
        if (inFlightRef.current) return;
        inFlightRef.current = true;
        const myRound = roundIdRef.current;
        try {
          pred = await predictStrokes(snap.strokes);
          setError(null);
        } catch (e) {
          setError(e.message);
        } finally {
          inFlightRef.current = false;
        }
        if (!pred || myRound !== roundIdRef.current || phaseRef.current !== "drawing") return;
        cacheRef.current = { sig: snap.signature, pred };
      }
      const top = pred.predictions[0];
      const entry = { t, label: top.label, confidence: top.confidence, strokes: snap.count, ink: snap.ink };
      historyRef.current.push(entry);
      setPrediction({ top5: pred.predictions, latencyMs: pred.latency_ms });
      const r = observe(engineRef.current, entry, cfgRef.current);
      engineRef.current = r.state;
      if (r.justDeclared) {
        setDeclared(r.state.declared);
        if (stopRef.current) finishRound(r.state.declared);
      }
    };
    const loop = setInterval(tick, DEFAULTS.tickMs);
    return () => { clearInterval(clock); clearInterval(loop); };
  }, [phase, finishRound]);

  // ---- result bookkeeping ------------------------------------------------
  const submitTarget = (target) => {
    const res = computeRoundResult({ ...finished, target });
    setResult(res);
    const next = [...rounds, res];
    setRounds(next);
    saveRounds(next);
  };
  const resetStats = () => { setRounds([]); saveRounds([]); };
  const stats = useMemo(() => summarize(rounds), [rounds]);

  const canDraw = phase !== "finished";
  const badge = {
    checking: "Connecting to the AI server… free hosts can take up to a minute to wake up",
    ready: `AI ready (${server.arch?.toUpperCase()}, ${server.classes.length} objects)`,
    no_model: "AI server has no model loaded",
    offline: `AI server unreachable at ${API_URL || "this site"}`,
  }[server.status];

  return (
    <div className="page">
      <header className="head">
        <h1>Draw &amp; Guess AI</h1>
        <p className="lede">Draw anything. Let's see how quickly AI can guess it!</p>
        <p className={`badge ${server.status}`}>
          <span className="dot" />{badge}
          {(server.status === "offline" || server.status === "no_model") && (
            <button className="link" onClick={connect}>Retry</button>
          )}
        </p>
      </header>

      <main className="grid">
        <section className="card canvas-card">
          <DrawingCanvas ref={canvasRef} locked={!canDraw} onStrokeStart={onStrokeStart} onChange={onCanvasChange} />
          <div className="toolbar">
            <button className="btn" onClick={() => canvasRef.current.undo()} disabled={!canDraw || strokeInfo.count === 0}>Undo</button>
            <button className="btn" onClick={resetRound} disabled={!canDraw || strokeInfo.count === 0}>Clear</button>
            <span className="spacer" />
            <button className="btn" onClick={() => finishRound()} disabled={phase !== "drawing"}>I'm finished</button>
            <button className={phase === "finished" ? "btn primary" : "btn"} onClick={resetRound}>New round</button>
          </div>
        </section>

        <div className="side">
          <PredictionPanel server={server} prediction={prediction} error={error} phase={phase}
            elapsedMs={elapsed} strokeCount={strokeInfo.count} threshold={cfg.confidenceThreshold} />
          {(declared || phase === "finished") && (
            <ResultCard key={roundNo} phase={phase} declared={declared} finished={finished} result={result}
              classes={server.classes} onSubmit={submitTarget} onSkip={resetRound} />
          )}
        </div>

        <StatsBar stats={stats} onReset={resetStats} />

        <details className="card rules">
          <summary>Guessing rules</summary>
          <p className="note">I announce a guess when the same object is my top choice with at least this confidence, several looks in a row.</p>
          <label>Confidence needed: {Math.round(cfg.confidenceThreshold * 100)}%
            <input type="range" min="0.3" max="0.95" step="0.05" value={cfg.confidenceThreshold}
              onChange={(e) => setCfg({ ...cfg, confidenceThreshold: Number(e.target.value) })} />
          </label>
          <label>Consecutive looks needed (one look every {DEFAULTS.tickMs} ms): {cfg.stableTicks}
            <input type="range" min="1" max="5" step="1" value={cfg.stableTicks}
              onChange={(e) => setCfg({ ...cfg, stableTicks: Number(e.target.value) })} />
          </label>
          <label className="check">
            <input type="checkbox" checked={stopOnGuess} onChange={(e) => setStopOnGuess(e.target.checked)} />
            End the round as soon as I guess
          </label>
        </details>
      </main>
    </div>
  );
}
