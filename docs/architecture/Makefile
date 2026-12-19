.DEFAULT_GOAL := help
.PHONY: help diagrams check validate

LIKEC4 := npx -y likec4@1.60.0

help:  ## List the targets
	@grep -E '^[a-z][a-z0-9-]*:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

validate:
	$(LIKEC4) validate .
	$(LIKEC4) format --check .

check: validate  ## Check the model, layouts and PNG names without a browser
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(LIKEC4) export json --skip-layout -o "$$tmp/model.json" . >/dev/null; \
	node -e 'console.log(Object.keys(require(process.argv[1]).views).sort().join("\n"))' "$$tmp/model.json" > "$$tmp/views"; \
	node -e 'console.log(Object.keys(require("./layouts.json")).sort().join("\n"))' > "$$tmp/layouts"; \
	ls img | sed 's/\.png$$//' | LC_ALL=C sort > "$$tmp/images"; \
	diff "$$tmp/views" "$$tmp/layouts"; diff "$$tmp/views" "$$tmp/images"

diagrams: validate  ## Render PNGs and a self-contained offline atlas
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(LIKEC4) export json --skip-layout -o "$$tmp/model.json" .; \
	uv run --no-project --with resvg-py==0.5.0 python -I artwork.py "$$tmp"; \
	mkdir -p ../../.local; mv "$$tmp/architecture.html" ../../.local/; \
	rm -rf img; mv "$$tmp/img" img
