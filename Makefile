.PHONY: install test lint fmt types check roms test-roms bench serve docker clean

install:
	pip install -e ".[dev,service,play]"

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

fmt:
	ruff check --fix .
	ruff format .

types:
	ty check

check: lint types test

roms:
	./scripts/fetch_test_roms.sh

test-roms: roms
	gbjit test $$(ls tests/roms/*.gb | grep -v dmg-acid2) --max-frames 6000 -v

bench:
	python benchmarks/bench.py

serve:
	gbjit serve --data-dir data

docker:
	docker build -t gbjit .

# numba caches compiled code per source file; after editing a module that other
# compiled modules call into, drop the cache so nothing stale is reused.
clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
