.PHONY: setup lint typecheck test check capture results demo

GPT_MODELS = gpt-full gpt-lora gpt-pretrained gpt-random-0 gpt-random-1 gpt-random-2
QWEN_MODELS = qwen2.5-0.5b qwen2.5-1.5b

setup:  ## install, with the MLX back end on Apple silicon
	uv sync --extra mlx

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

capture:  ## run every model; exit code 3 means "run it again to continue"
	uv run toolmri run --models $(GPT_MODELS)
	uv run toolmri run --models $(QWEN_MODELS)

results:  ## analyse cached hidden states, then rebuild the tables and the page
	uv run toolmri analyse
	uv run toolmri report

demo:  ## offline; replays stored readings when the trained GPT is not on this machine
	uv run toolmri demo
