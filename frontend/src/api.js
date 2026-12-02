import { API_URL } from "./config.js";

async function request(path, options) {
  let res;
  try {
    res = await fetch(`${API_URL}${path}`, options);
  } catch {
    throw new Error("Cannot reach the AI server. Is the backend running?");
  }
  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* body was not JSON */ }
    throw new Error(detail || `Server error (${res.status})`);
  }
  return res.json();
}

export const fetchHealth = () => request("/health");
export const fetchClasses = async () => (await request("/classes")).classes;

/** strokes: [[ [x, y], ... ], ...] with coordinates in 0..1 (canvas fractions). */
export const predictStrokes = (strokes) =>
  request("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ strokes, top_k: 5 }),
  });
