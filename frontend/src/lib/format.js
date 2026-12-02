export const titleCase = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");
export const seconds = (ms, digits = 1) => `${(ms / 1000).toFixed(digits)} s`;
export const percent = (x, digits = 0) => `${(x * 100).toFixed(digits)}%`;
