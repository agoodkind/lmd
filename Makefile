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
LMD_DEV = SWIFT_MK_BIN='$(SWIFT_MK_BIN)' swift Tools/lmd-dev.swift

LMD_MAINTENANCE_ROOT ?= $(CURDIR)
LMD_MAINTENANCE_JOBS ?= 4
LMD_MAINTENANCE_TEST_FILTER ?= LMDMaintenanceTests
LMD_MAINTENANCE_SWIFTPM_ARGS := \
	--build-system native \
	--jobs $(LMD_MAINTENANCE_JOBS) \
	-Xswiftc -explicit-module-build

# swift-mk integration

SWIFT_MK_MODULES := swift-build.mk swift-release.mk
SWIFT_MK_OWN_RUN := 1
SWIFT_MK_FRESH_VARIANT := $(CONFIG)

# swift-mk runs SWIFT_GENERATE_CMD before building or testing to prepare
# patched dependency packages under Products/Patched/SwiftLM. Invoke Make
# directly on Tools/prepare-sources/prepare.mk instead of the root Makefile,
# because running the root Makefile inside SWIFT_GENERATE_CMD runs
# bootstrap.mk a second time and can replace the active swift-makefile
# installation or erase its record of the previous build.
PATCH_RULES := Tools/prepare-sources/prepare.mk
SWIFT_GENERATE_CMD = $(MAKE) --silent --no-print-directory -f $(PATCH_RULES) prepare-sources
SWIFT_BUILD_CMD = $(LMD_DEV) build $(CONFIG)
SWIFT_TEST_CMD = $(LMD_DEV) test
SWIFT_CLEAN_CMD = $(LMD_DEV) clean
SWIFT_DEPLOY_CMD = $(LMD_DEV) install $(CONFIG)

# Lint and formatting scope

# List owned Swift directories explicitly and prune .build directories so
# SwiftLint and SwiftFormat skip the vendored swift-makefile checkout under
# Tools/.build.
SWIFT_SOURCE_ROOTS := \
	Packages \
	Sources \
	Tests \
	Tools/LMDToolSupport \
	Tools/lmd-dev \
	Tools/Tests \
	Tools/lmd-maintenance \
	Tools/MaintenanceTests \
	Tools/prepare-sources
SWIFT_OWNED_SWIFT_FILES := $(shell find $(SWIFT_SOURCE_ROOTS) -path '*/.build/*' -prune -o -name '*.swift' -print)
SWIFT_PACKAGE_MANIFESTS := Package.swift Tools/Package.swift Tools/lmd-dev.swift
SWIFT_MK_EXCLUDE_PATHS := ^Tools/.build/

SWIFT_FORMAT_TARGETS := $(SWIFT_OWNED_SWIFT_FILES) $(SWIFT_PACKAGE_MANIFESTS)
SWIFTLINT_TARGETS := $(SWIFT_FORMAT_TARGETS)
SWIFTLINT_EXCLUDE_PATHS := $(SWIFT_MK_EXCLUDE_PATHS)
SWIFTCHECK_EXTRA_TARGETS := $(SWIFT_FORMAT_TARGETS)
SWIFTCHECK_EXTRA_EXCLUDE_PATHS := $(SWIFT_MK_EXCLUDE_PATHS)

PERIPHERY_ARGS ?= scan --config $(SWIFT_MK_PERIPHERY_CONFIG) --strict -- \
	--build-system native --jobs 4 -Xswiftc -explicit-module-build

# Signing and release

# release-build runs prepare-sources and wraps this command in swift-mk build.
# lmd-dev ci-release builds Release binaries incrementally, signs all binaries
# and resource bundles once, notarizes the zip, and copies it into dist/.
SWIFT_MK_RELEASE_BUILD_CMD = $(LMD_DEV) ci-release dist

# Engine and patch rules

include bootstrap.mk
include $(PATCH_RULES)

preflight clean: $(PATCH_STAMP)
$(PATCH_STAMP): | swift-mk-bin

# swift-mk checks LMD's Swift sources to decide whether a repeat build can
# skip compilation. Those checks do not inspect patches/manifest.json or
# files under patches/, even though the patch catalog selects the upstream
# archive revisions and local changes that LMD compiles. Adding
# $(PATCH_STAMP) to SWIFT_MK_FRESH_INPUTS and the Git object hash of
# patches/manifest.json to SWIFT_MK_FRESH_CONFIG_KEY forces Make to rebuild
# when the patch catalog changes or source preparation updates
# Products/Patched/inputs, while unchanged builds skip compilation.
# The build stages the GGML license from LMD with the server.
SWIFT_MK_FRESH_INPUTS += $(PATCH_STAMP) Packages/LMDGGUF/LICENSE.ggml
SWIFT_MK_FRESH_CONFIG_KEY += $(shell git hash-object patches/manifest.json Packages/LMDGGUF/LICENSE.ggml)
SWIFT_MK_FRESH_CONFIG_KEY += RELEASE_TAG=$(RELEASE_TAG)

ifeq ($(origin SWIFT_BUILD_CMD),file)
SWIFT_MK_FRESH_PRODUCTS += $(addprefix Products/Build/$(CONFIG)/,lmd lmd-serve lmd-model-host swiftlm/SwiftLM swiftlm/LICENSE.ggml)
endif

# Disable the SwiftPM compile cache for targets that run Periphery because
# dead-code analysis requires fresh Swift index records.
lint check lint-deadcode build-check: SWIFT_MK_SWIFTPM_COMPILE_CACHE_ENABLED := NO

.PHONY: \
	toolchain preflight debug \
	test-integration test-tools list-tests maintenance-build maintenance-test \
	snapshot-update smoke video-smoke tui-qa log-smoke \
	install-debug uninstall \
	start-serve stop-serve restart-serve \
	test-daemon-up test-daemon-down test-daemon-status \
	run-serve run-tui run-bench \
	notary-setup sign notarize dist ci-sign ci-notarize

# Build swift-mk-bin before targets that invoke $(SWIFT_MK_BIN) directly so a
# fresh checkout compiles the helper binary first.
toolchain preflight ci-sign: swift-mk-bin

# Run build before developer targets that compile or launch LMD products so
# formatting and lint gates run first. ci-sign and ci-notarize omit this
# prerequisite because SWIFT_MK_RELEASE_BUILD_CMD runs build before signing.
debug install-debug test-integration snapshot-update \
run-serve run-tui run-bench smoke video-smoke tui-qa \
sign notarize dist: build

# Toolchain and build

toolchain:
	@"$(SWIFT_MK_BIN)" toolchain version

preflight:
	@$(LMD_DEV) preflight

debug:
	@$(LMD_DEV) debug

# Testing and maintenance

.PHONY: verify-build-reuse verify-package verify-archives verify-registry
verify-build-reuse verify-package verify-archives verify-registry: swift-mk-bin
verify-build-reuse:
	@$(if $(strip $(SWIFT_MK_API_REF_PINNED)),,env -u SWIFT_MK_API_REF )$(LMD_DEV) verify-build-reuse $(CONFIG)

verify-package:
	@$(LMD_DEV) verify-package

verify-archives: prepare-sources
	@$(LMD_DEV) verify-archives

verify-registry: prepare-sources
	@$(LMD_DEV) verify-registry

test verify-test: test-tools

test-integration:
	@SWIFT_TEST_CMD='SWIFT_MK_BIN="$(SWIFT_MK_BIN)" swift Tools/lmd-dev.swift test-integration' "$(SWIFT_MK_BIN)" test

test-tools: swift-mk-bin
	@SWIFT_TEST_CMD='"$(SWIFT_MK_BIN)" toolchain swiftpm test --package-path Tools --filter LMDDevTests' "$(SWIFT_MK_BIN)" test

list-tests: swift-mk-bin
	@SWIFT_TEST_CMD='swift test $(LMD_MAINTENANCE_SWIFTPM_ARGS) list --skip-build --disable-swift-testing' "$(SWIFT_MK_BIN)" test

maintenance-build: swift-mk-bin
	@$(MAKE) build SWIFT_BUILD_CMD='swift build $(LMD_MAINTENANCE_SWIFTPM_ARGS) --package-path "$(LMD_MAINTENANCE_ROOT)/Tools" --product lmd-maintenance'

maintenance-test: swift-mk-bin
	@SWIFT_TEST_CMD='swift test $(LMD_MAINTENANCE_SWIFTPM_ARGS) --package-path Tools --filter "$(LMD_MAINTENANCE_TEST_FILTER)"' "$(SWIFT_MK_BIN)" test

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
