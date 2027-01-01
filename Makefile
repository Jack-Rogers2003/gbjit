.PHONY: install test lint fmt types check roms test-roms bench serve docker clean

install:
	uv sync --all-extras

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

types:
	uv run ty check

check: lint types test

roms:
	uv run python scripts/fetch_test_roms.py

test-roms: roms
	uv run gbjit test $$(ls tests/roms/*.gb | grep -v dmg-acid2) --max-frames 6000 -v

bench:
	uv run python benchmarks/bench.py

serve:
	uv run gbjit serve --data-dir data

docker:
	docker build -t gbjit .

# numba caches compiled code per source file; after editing a module that other
# compiled modules call into, drop the cache so nothing stale is reused.
clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
