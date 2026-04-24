# ── Python ──────────────────────────────────────────────────────────────────
__pycache__/
*.py[cod]
*.pyo
*.pyd
*.egg
*.egg-info/
dist/
build/
.eggs/
*.whl

# ── Virtual environments ─────────────────────────────────────────────────────
.venv/
venv/
env/
ENV/

# ── Jupyter ──────────────────────────────────────────────────────────────────
.ipynb_checkpoints/
*.ipynb_checkpoints

# ── IDEs ─────────────────────────────────────────────────────────────────────
.vscode/
.idea/
*.sublime-project
*.sublime-workspace

# ── OS artefacts ─────────────────────────────────────────────────────────────
.DS_Store
Thumbs.db
desktop.ini

# ── Streamlit ────────────────────────────────────────────────────────────────
.streamlit/secrets.toml

# ── Secrets / credentials ────────────────────────────────────────────────────
*.env
.env
.env.*
secrets.yaml

# ── Large data / model binaries (add exceptions below if needed) ─────────────
# *.pkl          # uncomment if you want to exclude model weights from git
# data/*.csv     # uncomment if dataset is too large for git
