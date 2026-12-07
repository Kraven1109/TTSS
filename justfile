set dotenv-load := true
set dotenv-required := false

# Default shell — just picks windows-shell automatically when os() == "windows"
set shell := ["bash", "-cu"]
set windows-shell := ["powershell", "-NoLogo", "-NoProfile", "-Command"]

# C1 & C2: Must set UV_PROJECT_ENVIRONMENT before every run (.agents/AGENTS.md §Environment).
# Custom node shares venv with parent ComfyUI install or dedicated centralized env.
export UV_PROJECT_ENVIRONMENT := env_var_or_default("COMFYUI_TTSS_VENV", if os() == "windows" {
    "D:\\envs_AIO_win\\Comfy-env\\.venv"
} else {
    env_var_or_default("HOME", "/root") + "/envs_AIO/ComfyUI-TTSS/.venv"
})
export VIRTUAL_ENV := UV_PROJECT_ENVIRONMENT
export PYTHONUTF8 := "1"
export UV_NO_ENV_FILE := "1"

default:
	just --list

# ── Dependency sync (installs dev/lint/types into the SHARED env above) ──────

sync *args:
	uv sync --all-extras {{args}}

sync-all:
	uv sync --all-extras

# Sync ONLY lint + types groups — use when venv already has heavy TTS deps.
sync-quality:
	uv sync --group lint --group types

# ── Quality Control ──────────────────────────────────────────────────────────

lint:
	uv run ruff check ttss/ nodes.py tests/

fix:
	uv run ruff check --fix ttss/ nodes.py tests/
	uv run ruff format ttss/ nodes.py tests/

format:
	uv run ruff format ttss/ nodes.py tests/

format-check:
	uv run ruff format ttss/ nodes.py tests/ --check

typecheck:
	uv run pyright

# Run pytest unit tests
test:
	uv run pytest tests/ -v

quality: fix format-check typecheck test

# ── Diagnostic & Verification Test Suite (.agents/AGENTS.md §Quick Reference) ─

lint-stats:
	uv run ruff check --statistics ttss/ nodes.py tests/

pyright-stats:
	uv run pyright --stats

# Run full engine integration verification scripts
test-tts:
	uv run python tests/test_tts_engines.py

test-clone:
	uv run python tests/test_voice_cloning.py

test-sts:
	uv run python tests/test_sts_engines.py

test-all: test-tts test-clone test-sts

# Scan nodes.py + engine manifests for ComfyUI contract violations and dependency health
check-packages:
	uv run python tests/check_packages.py

# ── ComfyUI integration helpers ──────────────────────────────────────────────

# Copy/link this custom node into the parent ComfyUI/custom_nodes directory
COMFYUI_NODES_DIR := env_var_or_default("COMFYUI_PATH", "D:\\Apps\\ComfyUI_portable\\ComfyUI") + "\\custom_nodes"

install-node:
	if (Test-Path -LiteralPath "{{COMFYUI_NODES_DIR}}\\comfyUI-TTSS") { Write-Host "Already installed at {{COMFYUI_NODES_DIR}}\\comfyUI-TTSS — remove it first to reinstall."; exit 1 }; \
	New-Item -ItemType SymbolicLink -Path "{{COMFYUI_NODES_DIR}}\\comfyUI-TTSS" -Target (Get-Location).Path -Force

uninstall-node:
	if (Test-Path -LiteralPath "{{COMFYUI_NODES_DIR}}\\comfyUI-TTSS") { \
		Remove-Item "{{COMFYUI_NODES_DIR}}\\comfyUI-TTSS" -Force; \
		Write-Host "Removed symlink from {{COMFYUI_NODES_DIR}}\\comfyUI-TTSS" \
	} else { Write-Host "No symlink present at {{COMFYUI_NODES_DIR}}\\comfyUI-TTSS" }
