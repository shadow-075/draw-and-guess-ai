import { percent } from "../lib/format.js";

export default function StatsBar({ stats, onReset }) {
  const none = "n/a";
  return (
    <section className="card stats" aria-label="Session statistics">
      <h2>This browser's stats</h2>
      <div className="stat-grid">
        <div><span className="ro-value">{stats.totalRounds}</span><span className="ro-label">Rounds</span></div>
        <div><span className="ro-value">{stats.correctGuesses}</span><span className="ro-label">Correct guesses</span></div>
        <div><span className="ro-value">{stats.avgGuessSeconds === null ? none : `${stats.avgGuessSeconds.toFixed(1)} s`}</span>
          <span className="ro-label">Average guessing time</span></div>
        <div><span className="ro-value">{stats.avgCompletion === null ? none : percent(stats.avgCompletion)}</span>
          <span className="ro-label">Average completion at first correct prediction</span></div>
      </div>
      {stats.totalRounds > 0 && <button className="link" onClick={onReset}>Reset stats</button>}
    </section>
  );
}
