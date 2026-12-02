// `??` (not `||`) so that an EMPTY VITE_API_URL means "same origin".
export const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

// Game defaults. All can be changed live in the "Guessing rules" panel.
export const DEFAULTS = {
  tickMs: 500,               // how often the AI "looks" at the drawing (offline eval uses the same 500 ms)
  minInk: 0.03,              // wait for at least 3% of the canvas width of ink before guessing
  confidenceThreshold: 0.6,  // a guess needs at least this confidence...
  stableTicks: 2,            // ...on this many consecutive looks, with the same label
};

export { OTHER } from "./lib/constants.js";
