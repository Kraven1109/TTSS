set dotenv-load := true
set dotenv-required := false

# Default shell — just picks windows-shell automatically when os() == "windows"
set shell := ["bash", "-cu"]
set windows-shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

# Custom node shares venv with parent ComfyUI install (overridable via COMFYUI_TTSS_VENV / .env).
export UV_PROJECT_ENVIRONMENT := env_var_or_default("COMFYUI_TTSS_VENV", if os() == "windows" {
    "D:\\envs_AIO_win\\Comfy-env\\.venv"
} else {
    env_var_or_default("HOME", "/root") + "/envs_AIO/comfyUI_DATA1/.venv"
})
export VIRTUAL_ENV := UV_PROJECT_ENVIRONMENT
export PYTHONUTF8 := "1"
export UV_NO_ENV_FILE := "1"

default:
    just --list

# ── Universal Python Runner (never triggers uv sync on ComfyUI host venv) ────
[unix]
[positional-arguments]
py *args:
    uv run --no-sync python "$@"

[windows]
py *args:
    uv run --no-sync python {{args}}

# ── Quality Control (non-destructive, covers ALL nodes*.py + ttss/ + tests/) ─
lint:
    uvx ruff check ttss/ nodes*.py scripts/ tests/

fix:
    uvx ruff check --fix ttss/ nodes*.py scripts/ tests/
    uvx ruff format ttss/ nodes*.py scripts/ tests/

format:
    uvx ruff format ttss/ nodes*.py scripts/ tests/

format-check:
    uvx ruff format ttss/ nodes*.py scripts/ tests/ --check

[unix]
typecheck:
    uvx pyright --pythonpath "${UV_PROJECT_ENVIRONMENT}/bin/python"

[windows]
typecheck:
    uvx pyright --pythonpath "${env:UV_PROJECT_ENVIRONMENT}\Scripts\python.exe"

# Fast deterministic offline unit tests (<1s, no GPU / no network; ephemeral pytest overlay)
[unix]
[positional-arguments]
test *args:
    uv run --no-sync --with pytest python -m pytest tests/test_unit_core.py -v "$@"

[windows]
test *args:
    uv run --no-sync --with pytest python -m pytest tests/test_unit_core.py -v {{args}}

# Full CI quality gate (non-mutating: lint + format-check + typecheck + offline unit tests)
quality: lint format-check typecheck test

# ── On-Demand Mutation Testing (ephemeral overlay — never modifies ComfyUI venv) ──
[unix]
[positional-arguments]
mutate *args:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-sync --with "mutmut>=3.2.0" --with pytest mutmut run "$@"

[windows]
mutate *args:
    uv run --no-sync --with "mutmut>=3.2.0" --with pytest mutmut run {{args}}

[unix]
[positional-arguments]
mutate-results *args:
    uv run --no-sync --with "mutmut>=3.2.0" --with pytest mutmut results "$@"

[windows]
mutate-results *args:
    uv run --no-sync --with "mutmut>=3.2.0" --with pytest mutmut results {{args}}

[unix]
[positional-arguments]
mutate-summary *args:
    just py scripts/mutate_summary.py "$@"

[windows]
mutate-summary *args:
    just py scripts/mutate_summary.py {{args}}

[unix]
[positional-arguments]
mutate-show *args:
    uv run --no-sync --with "mutmut>=3.2.0" --with pytest mutmut show "$@"

[windows]
mutate-show *args:
    uv run --no-sync --with "mutmut>=3.2.0" --with pytest mutmut show {{args}}

[unix]
mutate-clean:
    rm -rf mutants

[windows]
mutate-clean:
    powershell -Command "Remove-Item -Recurse -Force mutants -ErrorAction SilentlyContinue"

# ── Diagnostic & Engine Integration Suites (GPU / Network) ───────────────────
lint-stats:
    uvx ruff check --statistics ttss/ nodes*.py scripts/ tests/

pyright-stats:
    uvx pyright --stats

test-tts:
    just py tests/test_tts_engines.py

test-clone:
    just py tests/test_voice_cloning.py

test-sts:
    just py tests/test_sts_engines.py

test-all: test-tts test-clone test-sts

check-packages:
    just py tests/check_packages.py

# ── Cleanup ──────────────────────────────────────────────────────────────────
[unix]
clean:
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete 2>/dev/null || true
    rm -rf .pytest_cache .ruff_cache mutants

[windows]
clean:
    powershell -Command "Get-ChildItem -Recurse -Filter '__pycache__' | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue; Get-ChildItem -Recurse -Filter '*.pyc' | Remove-Item -Force -ErrorAction SilentlyContinue; Remove-Item -Recurse -Force .pytest_cache, .ruff_cache, mutants -ErrorAction SilentlyContinue"
