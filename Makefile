export PATH := $(HOME)/.local/bin:$(PATH)

VERSION  = $(shell uv version --short)
TAG      = v$(VERSION)
ARTIFACT = goodwoolf-$(TAG).zip
REPO 	?= $(shell git remote get-url origin | sed -E 's#^(git@|ssh://git@|https://)[^:/]+[:/]##; s#\.git$$##')
MACHINE 			?= goodwoolf-machine
IMAGE 				?= localhost/goodwoolf:latest
CONTAINER 			?= goodwoolf
CONTAINER_USER		?=
PYTHON_VERSION		?= $(shell sed -n '1p' .python-version)
# Define data and models location
GOODWOOLF_DATA 		?= $(HOME)/.goodwoolf/data
GOODWOOLF_MODELS 	?= $(HOME)/.goodwoolf/models
GOODWOOLF_LEDGER 	?= $(HOME)/.goodwoolf/ledger
# Define machine specs and the disk size for swap
MACHINE_ARGS 		?= --cpus 3 --memory 4096 --disk-size 100 --swap 0 \
					--volume $(HOME):$(HOME) \
					--volume $(GOODWOOLF_DATA):$(GOODWOOLF_DATA) \
					--volume $(GOODWOOLF_MODELS):$(GOODWOOLF_MODELS) \
					--volume $(GOODWOOLF_LEDGER):$(GOODWOOLF_LEDGER)
# Machine swap must be smaller than its disk size
MACHINE_SWAP 		?= 80
# Define container specs
CONTAINER_ARGS		?= --cpus 2 --memory 3g --memory-swap 80g

# Setup Python environment
.PHONY: setup
setup:
	uv sync

# Run the test suite
.PHONY: test
test:
	uv run --extra dev pytest -q

# Install publish dependencies (twine, wheel)
.PHONY: setup-publish
setup-publish:
	uv pip install ".[publish]"

# Build distribution artifacts
.PHONY: build
build:
	uv build

# Publish to PyPi.org
.PHONY: publish
publish:
	uv publish

# Publish to test.PyPi.org
.PHONY: publish-test
publish-test:
	uv run python -m twine upload --repository testpypi dist/*

# Install editable
.PHONY: install-edit
install-edit:
	uv pip install -e .

# Uninstall editable
.PHONY: uninstall-edit
uninstall-edit:
	uv pip uninstall .

# Install from dist (non-editable)
.PHONY: install-dist
install-dist:
	uv pip install dist/goodwoolf-*.whl

# Uninstall from dist
.PHONY: uninstall-dist
uninstall-dist:
	uv pip uninstall goodwoolf

MACHINE_SWAP_SCRIPT = \
	set -euo pipefail; \
	if [ ! -f /var/swapfile ]; then \
		FS_TYPE=$$(df -T /var | tail -n 1 | tr -s " " | cut -d " " -f 2); \
		echo "Detected /var filesystem: $$FS_TYPE"; \
		if [ "$$FS_TYPE" = "btrfs" ]; then \
			btrfs filesystem mkswapfile --size $(MACHINE_SWAP)g /var/swapfile; \
		else \
			fallocate -l $(MACHINE_SWAP)G /var/swapfile; \
			chmod 600 /var/swapfile; \
			mkswap /var/swapfile; \
		fi; \
	fi; \
	if ! swapon --show=NAME --noheadings | grep -q /var/swapfile; then \
		swapon /var/swapfile; \
	fi; \
	touch /etc/fstab; \
	grep -q /var/swapfile /etc/fstab || echo /var/swapfile none swap sw 0 0 >> /etc/fstab; \
	swapon --show

# Machine management
.PHONY: machine-list machine-create machine-swap machine-start machine-stop machine-shell machine-remove
machine-list:
	podman machine ls
machine-create:
	podman machine init $(MACHINE_ARGS) $(MACHINE)
	$(MAKE) machine-start
	$(MAKE) machine-swap
machine-swap:
	printf '%s\n' '$(MACHINE_SWAP_SCRIPT)' | podman machine ssh $(MACHINE) sudo bash -s
machine-start:
	podman machine start $(MACHINE)
machine-stop:
	podman machine stop $(MACHINE)
machine-shell:
	podman machine ssh $(MACHINE)
machine-remove:
	podman machine rm -f $(MACHINE)
machine-stats:
	podman --connection $(MACHINE) stats --no-stream --no-reset

# Image management
.PHONY: image-list image-create image-create-dev image-remove
image-list:
	podman --connection $(MACHINE) images
image-create:
	podman --connection $(MACHINE) build \
	--build-arg PYTHON_VERSION=$(PYTHON_VERSION) \
	--tag $(IMAGE) \
	--file Dockerfile .
image-create-dev:
	podman --connection $(MACHINE) build \
	--build-arg PYTHON_VERSION=$(PYTHON_VERSION) \
	--tag $(IMAGE) \
	--file Dockerfile.dev .
image-remove:
	-podman --connection $(MACHINE) rmi -f $(IMAGE)
	podman --connection $(MACHINE) image prune -f

# Container management
.PHONY: container-list container-create container-create-dev container-start container-stop container-shell container-remove
container-list:
	podman --connection $(MACHINE) ps -a
container-create:
	mkdir -p $(GOODWOOLF_DATA) $(GOODWOOLF_MODELS) $(GOODWOOLF_LEDGER)
	podman --connection $(MACHINE) create $(CONTAINER_ARGS) \
	--userns=keep-id --name $(CONTAINER) \
	--env GOODWOOLF_DATA=/goodwoolf/data \
	--env GOODWOOLF_MODELS=/goodwoolf/models \
	--env GOODWOOLF_LEDGER=/goodwoolf/ledger \
	--volume $(HOME):$(HOME) \
	--volume $(GOODWOOLF_DATA):/goodwoolf/data \
	--volume $(GOODWOOLF_MODELS):/goodwoolf/models \
	--volume $(GOODWOOLF_LEDGER):/goodwoolf/ledger \
	--workdir /goodwoolf --tty --interactive \
	$(IMAGE)
	$(MAKE) container-start
container-create-dev:
	mkdir -p $(GOODWOOLF_DATA) $(GOODWOOLF_MODELS) $(GOODWOOLF_LEDGER)
	podman --connection $(MACHINE) create $(CONTAINER_ARGS) \
	--userns=keep-id --name $(CONTAINER) \
	--env GOODWOOLF_DATA=/goodwoolf/data \
	--env GOODWOOLF_MODELS=/goodwoolf/models \
	--env GOODWOOLF_LEDGER=/goodwoolf/ledger \
	--volume $(PWD)/src:/goodwoolf/src \
	--volume $(PWD)/uv.lock:/goodwoolf/uv.lock \
	--volume $(PWD)/pyproject.toml:/goodwoolf/pyproject.toml \
	--volume $(PWD)/.python-version:/goodwoolf/.python-version \
	--volume $(GOODWOOLF_DATA):/goodwoolf/data \
	--volume $(GOODWOOLF_MODELS):/goodwoolf/models \
	--volume $(GOODWOOLF_LEDGER):/goodwoolf/ledger \
	--workdir /goodwoolf --tty --interactive \
	$(IMAGE)
	$(MAKE) container-start
container-start:
	podman --connection $(MACHINE) start $(CONTAINER)
container-stop:
	podman --connection $(MACHINE) stop $(CONTAINER)
container-shell:
	podman --connection $(MACHINE) exec -it$(if $(CONTAINER_USER), --user $(CONTAINER_USER),) $(CONTAINER) bash
container-remove:
	podman --connection $(MACHINE) rm -f $(CONTAINER)

.PHONY: check-gh
check-gh:
	@command -v gh >/dev/null 2>&1 || \
		(echo "gh CLI not found." && exit 1)
	@gh auth status >/dev/null 2>&1 || \
		(echo "gh is not authenticated. Run 'gh auth login' or set GH_TOKEN." && exit 1)

.PHONY: delete-tag
delete-tag:
	-git tag -d $(TAG)
	git push origin --delete $(TAG)

.PHONY: delete-branch
delete-branch:
	-git branch -d $(BRANCH)
	git push origin --delete $(BRANCH)

.PHONY: tick-version
tick-version:
	uv version --bump patch

.PHONY: check-version
check-version:
	@test -n "$(VERSION)" || { echo "Could not read version from pyproject.toml."; exit 1; }
	@echo "Version: $(VERSION) (tag $(TAG))"
	@git fetch --tags --quiet origin
	@if git rev-parse -q --verify "refs/tags/$(TAG)" >/dev/null; then \
		[ "$$(git rev-parse "$(TAG)^{commit}")" = "$$(git rev-parse HEAD)" ] || \
		{ echo "Tag $(TAG) exists but does not point at HEAD. Bump the version first."; exit 1; }; \
	fi

.PHONY: check-release
check-release:
	@test -f RELEASE.md || { echo "RELEASE.md not found."; exit 1; }
	@test -z "$$(git status --porcelain)" || \
		{ echo "Working tree has uncommitted changes. Commit them first."; exit 1; }

.PHONY: release
release: check-gh check-version check-release
	$(MAKE) clean
	$(MAKE) build
	(cd dist && zip -rq ../$(ARTIFACT) .)
	@git rev-parse -q --verify "refs/tags/$(TAG)" >/dev/null || git tag $(TAG)
	git push origin HEAD $(TAG)
	@if gh release view $(TAG) --repo $(REPO) >/dev/null 2>&1; then \
		gh release upload $(TAG) $(ARTIFACT) --repo $(REPO) --clobber; \
		gh release edit $(TAG) --repo $(REPO) --title "$(TAG)" --notes-file RELEASE.md; \
	else \
		gh release create $(TAG) $(ARTIFACT) \
			--repo $(REPO) \
			--verify-tag \
			--title "$(TAG)" \
			--notes-file RELEASE.md; \
	fi

.PHONY: clean
clean:
	rm -f $(ARTIFACT)
	rm -rf dist/ build/ *.egg-info/ src/*.egg-info/
	rm -rf .pytest_cache/ .mypy_cache/ .ruff_cache/ .tox/ .nox/ htmlcov/ .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.py[cod]' -delete
