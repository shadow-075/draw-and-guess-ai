# Draw & Guess AI

A small web game: you draw on a canvas and a CNN tries to guess what it is *while you are still drawing*.

- **Model:** a small PyTorch CNN trained from scratch on Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset. It trains on partial drawings so it can guess early, and runs on CPU.
- **Backend:** FastAPI. The browser sends strokes and the server renders them and returns the top-5 predictions.
- **Frontend:** React and HTML Canvas. It shows live predictions, a timer and session stats, and the AI announces a guess once it is confident and consistent.
- **Research metric:** Time-to-First-Correct-Guess (TFCG) and accuracy at different drawing-completion levels, measured offline on the test set.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cd frontend && npm install && cd ..

python -m dataset.download_quickdraw --num-classes 10 --samples-per-class 1500
python -m dataset.preprocess --num-classes 10
python -m training.train_cnn --epochs 10 --workers 0

uvicorn backend.app.main:app --port 8000      # terminal 1
cd frontend && npm run dev                    # terminal 2 -> http://localhost:5173
```

Evaluate: `python -m evaluation.evaluate_cnn` and `python -m evaluation.early_guess` (results in `docs/results/`).

More detail (how it works, training options, deployment, troubleshooting): `docs/STUDY_GUIDE.md`.

Dataset: Quick, Draw! by Google, CC BY 4.0.