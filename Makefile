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

LMD_INDEX_ARGS := \
	--build-system native \
	--jobs 4 \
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
SWIFT_MK_BUILD_INPUTS := $(PATCH_STAMP)
SWIFT_MK_BUILD_SETTINGS := RELEASE_TAG=$(RELEASE_TAG)

ifeq ($(origin SWIFT_BUILD_CMD),file)
SWIFT_MK_BUILD_PRODUCTS := $(addprefix Products/Build/$(CONFIG)/,lmd lmd-serve lmd-model-host default.metallib)
endif

# Periphery needs fresh Swift index records for cross-module imports.
PERIPHERY_ARGS ?= scan --config .make/periphery.yml --strict -- $(LMD_INDEX_ARGS) -Xswiftc -Xfrontend -Xswiftc -no-cache-compile-job

include bootstrap.mk

preflight clean: $(PATCH_STAMP)

.PHONY: \
	toolchain preflight debug \
	test-integration test-tools list-tests \
	smoke video-smoke log-smoke \
	install-debug uninstall \
	start-serve stop-serve restart-serve \
	test-daemon-up test-daemon-down test-daemon-status \
	run-serve \
	notary-setup sign notarize dist ci-sign ci-notarize

debug install-debug: override CONFIG := Debug
run-serve sign notarize dist: override CONFIG := Release

debug install-debug test-integration \
run-serve smoke video-smoke \
sign notarize dist: build

# Toolchain and build

toolchain:
	@"$(SWIFT_MK_BIN)" toolchain version

preflight:
	@$(LMD_DEV) preflight

# Testing and maintenance

.PHONY: verify-build-reuse verify-package verify-archives
verify-build-reuse:
	@$(LMD_DEV) verify-build-reuse $(CONFIG)

verify-package:
	@$(LMD_DEV) verify-package

verify-archives: prepare-sources
	@$(LMD_DEV) verify-archives

test verify-test: test-tools

test-integration:
	@SWIFT_TEST_CMD='$(LMD_DEV) test-integration' "$(SWIFT_MK_BIN)" test

test-tools:
	@SWIFT_TEST_CMD='$(LMD_SWIFTPM) test --package-path Tools --filter LMDDevTests' "$(SWIFT_MK_BIN)" test

list-tests:
	@SWIFT_TEST_CMD='$(LMD_SWIFTPM) test -- list --skip-build --disable-swift-testing' "$(SWIFT_MK_BIN)" test

smoke:
	@$(LMD_DEV) smoke $(CONFIG)

video-smoke:
	@$(LMD_DEV) video-smoke $(CONFIG)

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
