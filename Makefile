#
#  Makefile
#  lmd
#
#  Shared build, test, clean, lint, format, and check targets run through
#  swift-mk so formatting and static-analysis gates cover LMD's own sources.
#  Tools/lmd-dev.swift runs compilation and developer subcommands.
#

# Configuration

TARGET ?=
CONFIG ?= Debug
LMD_DEV := swift Tools/lmd-dev.swift
LMD_SWIFTPM = "$(SWIFT_MK_BIN)" toolchain swiftpm

LMD_MAINTENANCE_ROOT ?= $(CURDIR)
LMD_MAINTENANCE_JOBS ?= 4
LMD_MAINTENANCE_TEST_FILTER ?= LMDMaintenanceTests
LMD_MAINTENANCE_SWIFTPM_ARGS := \
	--build-system native \
	--jobs $(LMD_MAINTENANCE_JOBS) \
	-Xswiftc -explicit-module-build

# swift-mk integration

# Include patch rules before the engine reads the stamp and products.
.DEFAULT_GOAL := help
PATCH_RULES := Tools/prepare-sources/prepare.mk
include $(PATCH_RULES)

SWIFT_GENERATE_CMD = $(MAKE) --no-print-directory -f $(PATCH_RULES) prepare-sources
SWIFT_BUILD_CMD = $(LMD_DEV) compile $(CONFIG)
SWIFT_TEST_CMD = $(LMD_DEV) test
SWIFT_CLEAN_CMD = $(LMD_DEV) clean
SWIFT_DEPLOY_CMD = $(LMD_DEV) install $(CONFIG)
SWIFT_MK_RELEASE_BUILD_CMD = $(LMD_DEV) ci-release dist
release-build: export SWIFT_MK_REQUIRED_SETTINGS := DEVELOPMENT_TEAM

SWIFT_MK_BUILD_VARIANT := $(CONFIG)
SWIFT_MK_BUILD_INPUTS := $(PATCH_STAMP) Packages/LMDGGUF/LICENSE.ggml deploy/pdf.sb
SWIFT_MK_BUILD_SETTINGS := RELEASE_TAG=$(RELEASE_TAG)

ifeq ($(origin SWIFT_BUILD_CMD),file)
SWIFT_MK_BUILD_PRODUCTS := $(addprefix Products/Build/$(CONFIG)/,lmd lmd-serve lmd-model-host default.metallib swiftlm/SwiftLM swiftlm/default.metallib swiftlm/LICENSE.ggml pdf.sb)
endif

# Periphery needs fresh Swift index records for cross-module imports.
PERIPHERY_ARGS ?= scan --config .make/periphery.yml --strict -- $(LMD_MAINTENANCE_SWIFTPM_ARGS) -Xswiftc -Xfrontend -Xswiftc -no-cache-compile-job

SWIFT_MK_BASE_URL := https://raw.githubusercontent.com/agoodkind/swift-makefile/agoodkind/engine-in-binary
SWIFT_MK_RELEASE_TAG := 26.12.29-pre.202612290005+4612d52
include bootstrap.mk

preflight clean: $(PATCH_STAMP)

.PHONY: \
	toolchain preflight debug \
	test-integration test-tools list-tests maintenance-build maintenance-test \
	snapshot-update smoke video-smoke tui-qa log-smoke \
	install-debug uninstall \
	start-serve stop-serve restart-serve \
	test-daemon-up test-daemon-down test-daemon-status \
	run-serve run-tui run-bench \
	notary-setup sign notarize dist ci-sign ci-notarize

debug install-debug: override CONFIG := Debug
run-serve run-tui run-bench sign notarize dist: override CONFIG := Release

debug install-debug test-integration snapshot-update \
run-serve run-tui run-bench smoke video-smoke tui-qa \
sign notarize dist: build

# Toolchain and build

toolchain:
	@"$(SWIFT_MK_BIN)" toolchain version

preflight:
	@$(LMD_DEV) preflight

# Testing and maintenance

.PHONY: verify-build-reuse verify-package verify-archives verify-registry
verify-build-reuse:
	@$(LMD_DEV) verify-build-reuse $(CONFIG)

verify-package:
	@$(LMD_DEV) verify-package

verify-archives: prepare-sources
	@$(LMD_DEV) verify-archives

verify-registry: prepare-sources
	@$(LMD_DEV) verify-registry

test verify-test: test-tools

test-integration:
	@SWIFT_TEST_CMD='$(LMD_DEV) test-integration' "$(SWIFT_MK_BIN)" test

test-tools:
	@SWIFT_TEST_CMD='$(LMD_SWIFTPM) test --package-path Tools --filter LMDDevTests' "$(SWIFT_MK_BIN)" test

list-tests:
	@SWIFT_TEST_CMD='$(LMD_SWIFTPM) test -- list --skip-build --disable-swift-testing' "$(SWIFT_MK_BIN)" test

maintenance-build:
	@$(MAKE) build SWIFT_MK_BUILD_VARIANT=maintenance SWIFT_MK_BUILD_PRODUCTS=Tools/.build/debug/lmd-maintenance SWIFT_BUILD_CMD='$(LMD_SWIFTPM) build --package-path "$(LMD_MAINTENANCE_ROOT)/Tools" --product lmd-maintenance -- $(LMD_MAINTENANCE_SWIFTPM_ARGS)'

maintenance-test:
	@SWIFT_TEST_CMD='$(LMD_SWIFTPM) test --package-path Tools --filter "$(LMD_MAINTENANCE_TEST_FILTER)" -- $(LMD_MAINTENANCE_SWIFTPM_ARGS)' "$(SWIFT_MK_BIN)" test

snapshot-update:
	@$(LMD_DEV) snapshot-update

smoke:
	@$(LMD_DEV) smoke $(CONFIG)

video-smoke:
	@$(LMD_DEV) video-smoke $(CONFIG)

tui-qa:
	@$(LMD_DEV) tui-qa $(TARGET)

log-smoke:
	@$(LMD_DEV) log-smoke

# Service lifecycle

install-debug:
	@CONFIG=Debug $(LMD_DEV) install Debug

uninstall:
	@$(LMD_DEV) uninstall

start-serve:
	@$(LMD_DEV) start-serve

stop-serve:
	@$(LMD_DEV) stop-serve

restart-serve:
	@$(LMD_DEV) restart-serve

test-daemon-up:
	@$(LMD_DEV) test-daemon up

test-daemon-down:
	@$(LMD_DEV) test-daemon down

test-daemon-status:
	@$(LMD_DEV) test-daemon status

run-serve:
	@$(LMD_DEV) run-serve

run-tui:
	@$(LMD_DEV) run-tui

run-bench:
	@$(LMD_DEV) run-bench

# Signing and distribution

notary-setup:
	@$(LMD_DEV) notary-setup

sign:
	@$(LMD_DEV) sign

notarize:
	@$(LMD_DEV) notarize

dist:
	@CONFIG=Release $(LMD_DEV) dist

ci-sign:
	@$(LMD_DEV) ci-sign

ci-notarize:
	@$(LMD_DEV) ci-notarize
