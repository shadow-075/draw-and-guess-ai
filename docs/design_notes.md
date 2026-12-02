# Design notes (short)

| Decision | Reason |
|---|---|
| Browser sends **strokes**, backend renders the image | One Python `render()` is used for training, evaluation and serving, so there is no train/serve skew. |
| Raw `.ndjson` (with timestamps), RDP-simplified to 0..255 | Timestamps make Time-to-First-Correct-Guess measurable in real seconds. |
| Prefix augmentation (random % of ink) during training | A model trained only on finished drawings is poor on the first strokes. |
| Completion = ink length so far / total ink | Needs the finished drawing, so it exists **offline only**. The live app reports completion relative to the drawing at round end. |
| Live loop and offline replay both "look" every 500 ms | The offline TFCG simulation then reflects the live game. |
| Declared guess = same label, confidence >= threshold, N looks in a row | Avoids announcing lucky one-frame spikes. A declaration is a claim, not a verified answer; correctness is decided after the round from the user's label. |
| Class-weighted loss + stratified split, weights from train only | Handles imbalance without leaking validation/test information. |
| Single-process deployment option (FastAPI serves `frontend/dist`) | One free service, no CORS. |
