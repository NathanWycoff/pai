# Quiz tutor prototype

A chat tutor for weekly quiz prep. The tutor opens each week's chat itself: a short summary of the
topic, a few options for what to practice, and a question about where to start; it then gives
practice problems based on the student's choice. The model gets a system briefing, and a short
reminder of its job is appended (invisibly to the student) to the student's newest message.

## Run it (Windows, macOS, Linux)

1. Install [uv](https://docs.astral.sh/uv/) once. Windows, in PowerShell:

       powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

2. Start the app: double-click `run.bat` (Windows) or run `./run.sh` (macOS/Linux), or from a
   terminal in this folder:

       uv run streamlit run app.py

   The first run downloads Python if needed, the dependencies (~1.3 GB, CPU-only torch on
   Windows/Linux) and the model weights (~1 GB for the default model), then opens the browser at
   http://localhost:8501. Later runs start in seconds; the model loads on the first message.

No admin rights, no GPU, no separate Python install needed. 8 GB RAM is enough for the default
model; ~16 GB for a 3B model.

## Settings

Edit `settings.env` (plain `KEY=value` lines) and restart the app. An environment variable of the
same name overrides the file. Put API keys and personal overrides in `settings.local.env`
(same format, git-ignored, takes precedence over `settings.env`).

- `LLM_BACKEND`: `hf` (model runs inside the app), `api` (an OpenAI-compatible server such as
  Ollama or LM Studio, with `LLM_BASE_URL`, `LLM_API_KEY`), or `stub` (canned reply, no model)
- `LLM_MODEL`: a Hugging Face chat model id, e.g. `Qwen/Qwen2.5-0.5B-Instruct` (default, fast but
  weak), `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`
- `LLM_MAX_TOKENS` (hf backend), `LLM_TEMPERATURE`, `TUTOR_COURSE`, `TUTOR_DB`

Model weights are cached in `~/.cache/huggingface` (Windows: `%USERPROFILE%\.cache\huggingface`);
set `HF_HOME` to move them.

## Edit the tutor while it runs

Changes apply to the next message:

- `harness/situation.md`: the briefing sent once as the system prompt
- `harness/opening.md`: the hidden instruction the tutor answers with its first message, when a
  student opens a week with no history (use a new Student ID in the sidebar to see it again)
- `harness/reminder.md`: the reminder block
- `quizzes/weekNN.yaml`: one file per week (must have a `topic`)

Placeholders: `{{course}}` (`TUTOR_COURSE`), `{{topic}}`, `{{quiz}}`. Files are read as UTF-8.

The sidebar sets how often the reminder is sent and shows the last request exactly as the model
received it. Every turn is logged to `tutor.db` (SQLite, table `turns`); the `reminder` column
holds the hidden text that accompanied that reply (the reminder, or for the opening message the
opening instruction), or NULL.

## Without uv

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    streamlit run app.py

## On the Unity cluster

`source cluster.env` on a compute node first: it puts the venv, uv cache, model weights and
`tutor.db` on /work and sets thread counts from the allocation. Then
`uv run streamlit run app.py --server.headless true` and reach it through an SSH tunnel.
