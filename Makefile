# SPDX-License-Identifier: MIT OR Apache-2.0

.PHONY: precommit documents policy clippy clippy-all portable check check-core test doc models-check package package-list release-check clean

NEUTRAL = -p logit-loom-models -p logit-loom-core -p logit-loom-executor -p logit-loom -p logit-loom-diffusion -p logit-loom-tokenizer

precommit: documents policy clippy

documents:
	@test "$$(git config --get core.hooksPath)" = .githooks && test -x .githooks/pre-commit || \
		{ echo 'Install the tracked hook with git config core.hooksPath .githooks' >&2; exit 1; }
	python3 -B tools/check.py

policy:
	cargo fmt --all --check
	cargo deny --locked check bans sources

# Library and binary targets are linted on their own, so an item that only a
# test calls is reported as dead.
clippy:
	CARGO_ENCODED_RUSTFLAGS='' cargo clippy --workspace --lib --bins --locked -- \
		-D warnings -D unused -D unreachable-pub -D clippy::allow_attributes \
		-D clippy::used_underscore_binding -D clippy::needless_pass_by_value \
		-D clippy::trivially_copy_pass_by_ref -D clippy::redundant_clone

clippy-all:
	cargo clippy --workspace --all-targets --locked -- -D warnings

# Every check that needs no workstation tool. Hosted CI runs this target.
portable: policy clippy clippy-all models-check

check: precommit portable

test:
	cargo test --workspace --all-targets --locked
	cargo test --workspace --doc --locked

check-core: models-check
	cargo fmt --all --check
	cargo clippy $(NEUTRAL) --all-targets --locked -- -D warnings
	cargo test $(NEUTRAL) --all-targets --locked
	cargo test $(NEUTRAL) --doc --locked

models-check:
	cargo run --quiet --locked -p logit-loom-xtask -- models check

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

package:
	cargo package -p logit-loom-core --locked
	cargo package -p logit-loom-executor --locked
	cargo package -p logit-loom-models --locked
	cargo package -p logit-loom --locked
	cargo package -p logit-loom-diffusion --locked
	cargo package -p logit-loom-llamacpp --locked
	cargo package -p logit-loom-runtime --locked
	cargo package -p logit-loom-diffusion-sdcpp --locked

package-list:
	cargo package -p logit-loom-core --allow-dirty --list
	cargo package -p logit-loom-executor --allow-dirty --list
	cargo package -p logit-loom-models --allow-dirty --list
	cargo package -p logit-loom --allow-dirty --list
	cargo package -p logit-loom-diffusion --allow-dirty --list
	cargo package -p logit-loom-llamacpp --allow-dirty --list
	cargo package -p logit-loom-runtime --allow-dirty --list
	cargo package -p logit-loom-diffusion-sdcpp --allow-dirty --list

release-check:
	scripts/release-check.sh

clean:
	cargo clean
