import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";

// Strokes are stored in canvas FRACTIONS (0..1), so the drawing survives window resizes
// and the backend receives resolution-independent coordinates.
function inkOf(strokes) {
  let total = 0;
  for (const s of strokes) {
    for (let i = 1; i < s.length; i++) total += Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]);
  }
  return total; // in canvas-widths
}

const lineWidth = (size) => Math.max(3, size / 110);

function strokePath(ctx, s, size) {
  ctx.beginPath();
  ctx.moveTo(s[0][0] * size, s[0][1] * size);
  if (s.length === 1) ctx.lineTo(s[0][0] * size + 0.01, s[0][1] * size); // a tap becomes a dot
  for (let i = 1; i < s.length; i++) ctx.lineTo(s[i][0] * size, s[i][1] * size);
  ctx.stroke();
}

/**
 * Imperative API (via ref): getSnapshot(), undo(), clear().
 * The component owns the stroke data; the parent polls getSnapshot() on its own timer, so
 * mouse-move events never cause React re-renders or network requests.
 */
const DrawingCanvas = forwardRef(function DrawingCanvas({ locked, onStrokeStart, onChange }, ref) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const strokes = useRef([]);
  const activeId = useRef(null);
  const callbacks = useRef({});
  callbacks.current = { onStrokeStart, onChange };
  const [size, setSize] = useState(0);

  const notify = () =>
    callbacks.current.onChange?.({ count: strokes.current.length, ink: inkOf(strokes.current) });

  const paint = useCallback(() => {
    const c = canvasRef.current;
    if (!c || !size) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(size * dpr); // resizing also clears the bitmap
    c.height = Math.round(size * dpr);
    const ctx = c.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, size, size);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = lineWidth(size);
    ctx.strokeStyle = "#1b2333";
    for (const s of strokes.current) strokePath(ctx, s, size);
  }, [size]);

  useEffect(() => {
    const ro = new ResizeObserver(([entry]) => setSize(Math.floor(entry.contentRect.width)));
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);
  useEffect(paint, [paint]);

  useImperativeHandle(ref, () => ({
    getSnapshot() {
      const s = strokes.current;
      const points = s.reduce((n, st) => n + st.length, 0);
      return { strokes: s.map((st) => st.map((p) => [p[0], p[1]])), count: s.length, ink: inkOf(s),
               signature: `${s.length}:${points}` };
    },
    undo() { strokes.current.pop(); paint(); notify(); },
    clear() { strokes.current = []; paint(); notify(); },
  }), [paint]);

  const pos = (e) => {
    const r = canvasRef.current.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  };

  const down = (e) => {
    if (locked || activeId.current !== null) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    activeId.current = e.pointerId;
    const p = pos(e);
    strokes.current.push([p]);
    strokePath(canvasRef.current.getContext("2d"), [p], size);
    callbacks.current.onStrokeStart?.();
    notify();
  };
  const move = (e) => {
    if (locked || activeId.current !== e.pointerId) return;
    const s = strokes.current[strokes.current.length - 1];
    const prev = s[s.length - 1];
    const p = pos(e);
    s.push(p);
    strokePath(canvasRef.current.getContext("2d"), [prev, p], size);
  };
  const up = (e) => {
    if (activeId.current !== e.pointerId) return;
    activeId.current = null;
    notify();
  };

  return (
    <div className="canvas-wrap" ref={wrapRef}>
      <canvas
        ref={canvasRef}
        className={locked ? "canvas locked" : "canvas"}
        aria-label="Drawing canvas"
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
      />
    </div>
  );
});

export default DrawingCanvas;
