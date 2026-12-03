#!/bin/sh
# Start the tutor (macOS/Linux). Needs uv: https://docs.astral.sh/uv/
cd "$(dirname "$0")" && exec uv run streamlit run app.py "$@"
