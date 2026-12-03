"""Quiz-tutor harness: a system briefing plus a short reminder re-injected as the chat goes on.

All text the model sees lives in harness/ and quizzes/ and is re-read on every turn,
so edits apply to the next message without a restart.

Model inside this process, weights from Hugging Face:
    export LLM_BACKEND=hf
    export LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct     # any chat model id on the Hub
Or a model server such as Ollama:
    export LLM_BASE_URL=http://localhost:11434/v1
    export LLM_MODEL=llama3.2:1b
With neither set, a canned stub answers so the UI and logging can be tried offline.
"""
import os
import re
import sqlite3
import time
from pathlib import Path

import yaml

HERE = Path(__file__).parent


def _load_settings(path):
    """KEY=value lines from a settings file. Settings already present take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            os.environ.setdefault(key, value.strip('"').strip("'"))


# Precedence: real environment variables, then settings.local.env (git-ignored: API keys,
# personal overrides), then settings.env (shared defaults).
_load_settings(HERE / "settings.local.env")
_load_settings(HERE / "settings.env")
DB_PATH = Path(os.environ.get("TUTOR_DB", HERE / "tutor.db"))


# ---------- storage ----------

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute(
        "CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, ts REAL, student TEXT,"
        " week TEXT, role TEXT, content TEXT, reminder TEXT)"
    )
    if "reminder" not in [r["name"] for r in con.execute("PRAGMA table_info(turns)")]:
        con.execute("ALTER TABLE turns ADD COLUMN reminder TEXT")  # db from the earlier version
    return con


def log_turn(student, week, role, content, reminder=None):
    with db() as con:
        con.execute(
            "INSERT INTO turns (ts, student, week, role, content, reminder) VALUES (?,?,?,?,?,?)",
            (time.time(), student, week, role, content, reminder),
        )


def history(student, week):
    with db() as con:
        rows = con.execute(
            "SELECT role, content, reminder FROM turns WHERE student=? AND week=? ORDER BY id",
            (student, week),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------- harness text ----------

def list_weeks():
    return sorted(p.stem for p in (HERE / "quizzes").glob("*.yaml"))


def load_quiz(week):
    return yaml.safe_load((HERE / "quizzes" / f"{week}.yaml").read_text(encoding="utf-8"))


def render(name, quiz):
    """Read harness/<name>.md from disk and fill its {{placeholders}}."""
    text = (HERE / "harness" / f"{name}.md").read_text(encoding="utf-8").strip()
    values = {
        "course": os.environ.get("TUTOR_COURSE", "this course"),
        "topic": str(quiz.get("topic", "this week's topic")),
        "quiz": yaml.safe_dump(quiz, sort_keys=False).strip(),
    }
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    if left := re.search(r"\{\{.*?\}\}", text):
        raise ValueError(f"harness/{name}.md: unknown placeholder {left.group(0)}")
    return text


def build_messages(quiz, turns, every=1):
    """System briefing + conversation. The reminder is appended to the newest student message
    when the number of student messages so far is a multiple of `every` (0 = never).
    Returns (messages, reminder_text_or_None)."""
    msgs = [{"role": "system", "content": render("situation", quiz)}]
    for t in turns:
        if t["role"] == "assistant" and msgs[-1]["role"] != "user" and t.get("reminder"):
            # The tutor's opening message: re-send the hidden instruction it answered, so the
            # conversation is what the model actually saw (and starts with a user turn, which
            # some chat templates require).
            msgs.append({"role": "user", "content": t["reminder"]})
        msgs.append({"role": t["role"], "content": t["content"]})
    n_student = sum(t["role"] == "user" for t in turns)
    if not (every and n_student and n_student % every == 0 and msgs[-1]["role"] == "user"):
        return msgs, None
    reminder = render("reminder", quiz)
    msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + reminder}
    return msgs, reminder


def opening_messages(quiz):
    """What the model is sent to write its first message: the briefing plus the hidden
    instruction in harness/opening.md, in place of a student message."""
    opening = render("opening", quiz)
    return [{"role": "system", "content": render("situation", quiz)},
            {"role": "user", "content": opening}], opening


# ---------- LLM ----------

HF_DEFAULT = "Qwen/Qwen2.5-0.5B-Instruct"  # tiny, ungated; only good for testing the pipeline
_hf = {}  # model name -> (tokenizer, model), loaded once and kept while the app runs


def _hf_load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = os.environ.get("LLM_MODEL", HF_DEFAULT)
    if name not in _hf:
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(name)  # first use downloads to ~/.cache/huggingface
        # bf16 is slow or unsupported on many laptop CPUs: float32 there, the model's own dtype on GPU
        dtype = torch.float32 if device == "cpu" else "auto"
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        _hf[name] = (tok, model)
    return _hf[name]


def hf_prompt(messages):
    """The single string the model actually reads: messages pushed through its chat template."""
    tok, _ = _hf_load()
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def hf_chat(messages):
    """Run a Hugging Face model inside this process. No server, no API key."""
    import torch

    tok, model = _hf_load()
    inputs = tok(hf_prompt(messages), return_tensors="pt", add_special_tokens=False).to(model.device)
    temp = float(os.environ.get("LLM_TEMPERATURE", 0.7))
    sampling = {"do_sample": True, "temperature": temp} if temp > 0 else {"do_sample": False}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=int(os.environ.get("LLM_MAX_TOKENS", 400)),
                             pad_token_id=tok.eos_token_id, **sampling)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def api_chat(messages):
    """Talk to an OpenAI-compatible server (Ollama, llama.cpp, vLLM, a hosted API)."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("LLM_API_KEY", "none"),
                    base_url=os.environ.get("LLM_BASE_URL") or None, timeout=120)
    out = client.chat.completions.create(
        model=os.environ["LLM_MODEL"], messages=messages,
        temperature=float(os.environ.get("LLM_TEMPERATURE", 0.7)),
    )
    return out.choices[0].message.content or ""


def backend():
    """LLM_BACKEND=hf | api | stub. Unset: api if LLM_BASE_URL or LLM_API_KEY is set, else stub."""
    default = "api" if os.environ.get("LLM_BASE_URL") or os.environ.get("LLM_API_KEY") else "stub"
    return os.environ.get("LLM_BACKEND", default)


def llm_chat(messages):
    kind = backend()
    if kind == "hf":
        return hf_chat(messages)
    if kind == "api":
        return api_chat(messages)
    return "(offline stub: set LLM_BACKEND=hf, or LLM_BASE_URL and LLM_MODEL, to get a real reply)"


def _clean(reply):
    return re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()


def opening_turn(student, week, chat=llm_chat):
    """The tutor speaks first: summarize the week's topic, suggest what to practice, ask where
    to start. Logged as an assistant turn whose `reminder` column holds the hidden instruction."""
    msgs, opening = opening_messages(load_quiz(week))
    text = _clean(chat(msgs))
    log_turn(student, week, "assistant", text, opening)
    return {"content": text, "reminder": opening, "messages": msgs}


def tutor_turn(student, week, user_msg, every=1, chat=llm_chat):
    """Log the student's message, call the model, log and return its reply."""
    log_turn(student, week, "user", user_msg)
    msgs, reminder = build_messages(load_quiz(week), history(student, week), every)
    text = _clean(chat(msgs))
    log_turn(student, week, "assistant", text, reminder)
    return {"content": text, "reminder": reminder, "messages": msgs}
