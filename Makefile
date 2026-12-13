#
#  Makefile
#  lmd
#
#  Shared build, test, clean, lint, format, and check targets run through
#  swift-mk so formatting and static-analysis gates cover LMD's own sources.
#  Tools/lmd-dev.swift runs the actual compilation and developer subcommands.
#

TARGET ?=
CONFIG ?= Debug
LMD_DEV = SWIFT_MK_BIN="$(SWIFT_MK_BIN)" swift Tools/lmd-dev.swift
LMD_MAINTENANCE_ROOT ?= $(CURDIR)
LMD_MAINTENANCE_JOBS ?= 4
LMD_MAINTENANCE_TEST_FILTER ?= LMDMaintenanceTests
LMD_MAINTENANCE_SWIFTPM_ARGS := --build-system native --jobs $(LMD_MAINTENANCE_JOBS) -Xswiftc -explicit-module-build

SWIFT_MK_MODULES := swift-build.mk swift-release.mk
SWIFT_MK_OWN_RUN := 1

# swift-mk runs SWIFT_GENERATE_CMD before building or testing to prepare the
# local patched dependency packages under Products/Patched/SwiftLM. Invoke
# Make directly on Tools/prepare-sources/prepare.mk rather than the root
# Makefile, because running the root Makefile inside SWIFT_GENERATE_CMD
# executes bootstrap.mk a second time, which can replace the active
# swift-makefile installation and erase its record of the previous build.
PATCH_RULES := Tools/prepare-sources/prepare.mk
SWIFT_GENERATE_CMD = $(MAKE) --no-print-directory -f $(PATCH_RULES) prepare-sources
SWIFT_BUILD_CMD = $(LMD_DEV) build $(CONFIG)
SWIFT_TEST_CMD = $(LMD_DEV) test
SWIFT_CLEAN_CMD = $(LMD_DEV) clean
SWIFT_DEPLOY_CMD = $(LMD_DEV) install $(CONFIG)

# List owned Swift source directories explicitly and prune any .build directory
# so SwiftLint and SwiftFormat skip the vendored swift-makefile checkout under
# Tools/.build.
SWIFT_SOURCE_ROOTS := Sources Tests Tools/lmd-dev Tools/Tests Tools/lmd-maintenance Tools/MaintenanceTests Tools/prepare-sources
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

# After build finishes, swift-mk signs these bare command-line binaries and
# resource bundles using <prefix>.<basename> when a signing identity is
# configured in CI. Local unsigned Debug builds skip signing.
SWIFT_MK_SIGN_PRODUCTS := Products/Build/$(CONFIG)/lmd Products/Build/$(CONFIG)/lmd-serve Products/Build/$(CONFIG)/swiftlm/SwiftLM
SWIFT_MK_SIGN_BUNDLES_DIR := Products/Build/$(CONFIG)
SWIFT_MK_SIGN_IDENTIFIER_PREFIX := io.goodkind.lmd

# SWIFT_MK_RELEASE_BUILD_CMD builds Release binaries, signs and notarizes
# bare command-line zips with lmd-dev, and copies archives into dist/.
# Set _SWIFT_MK_PROVISIONED=1 so nested Make calls reuse the engine snapshot
# already provisioned by release-build instead of repeating network lookups.
SWIFT_MK_RELEASE_BUILD_CMD := _SWIFT_MK_PROVISIONED=1 $(MAKE) SWIFT_MK_SKIP_FETCH=1 build CONFIG=Release && _SWIFT_MK_PROVISIONED=1 $(MAKE) SWIFT_MK_SKIP_FETCH=1 ci-sign && _SWIFT_MK_PROVISIONED=1 $(MAKE) SWIFT_MK_SKIP_FETCH=1 ci-notarize && cp Products/lmd-*.zip dist/

include bootstrap.mk

include $(PATCH_RULES)
preflight clean: $(PATCH_STAMP)

# When swift-mk runs build, test, or check, it checks LMD's Swift source
# files to decide whether a repeat build can skip compilation. Those Swift
# source checks do not inspect patches/manifest.json or the patch files
# under patches/, even though the patch catalog selects the upstream
# archive revisions and local changes that LMD compiles. Adding
# $(PATCH_STAMP) to SWIFT_MK_FRESH_INPUTS and the Git object hash of
# patches/manifest.json to SWIFT_MK_FRESH_CONFIG_KEY forces Make to rebuild
# whenever the patch catalog changes or source preparation updates
# Products/Patched/inputs, while unchanged builds still skip compilation.
SWIFT_MK_FRESH_INPUTS += $(PATCH_STAMP)
SWIFT_MK_FRESH_CONFIG_KEY += $(shell git hash-object patches/manifest.json)

# Disable the SwiftPM compile cache for targets that run Periphery because
# dead-code analysis requires fresh Swift index records.
lint check lint-deadcode build-check: SWIFT_MK_SWIFTPM_COMPILE_CACHE_ENABLED := NO

.PHONY: toolchain preflight debug test-integration test-tools list-tests maintenance-build maintenance-test install-debug \
        uninstall run-serve run-tui run-bench stop-serve start-serve restart-serve \
        test-daemon-up test-daemon-down test-daemon-status \
        snapshot-update log-smoke tui-qa smoke video-smoke \
        sign notarize notary-setup dist ci-sign ci-notarize

# Build swift-mk-bin before targets that invoke $(SWIFT_MK_BIN) directly so a
# fresh checkout compiles the helper binary first.
toolchain preflight ci-sign: swift-mk-bin

# Run the gated build target before developer commands that compile or launch
# LMD products so formatting and lint checks always run first. ci-sign and
# ci-notarize omit this prerequisite because SWIFT_MK_RELEASE_BUILD_CMD runs
# build before signing.
debug install-debug test-integration snapshot-update \
        run-serve run-tui run-bench smoke video-smoke tui-qa \
        sign notarize dist: build

toolchain:
	@"$(SWIFT_MK_BIN)" toolchain version

preflight:
	@"$(SWIFT_MK_BIN)" toolchain version
	@"$(SWIFT_MK_BIN)" toolchain download-component MetalToolchain

debug:
	@$(LMD_DEV) debug

test-integration:
	@$(LMD_DEV) test-integration

test verify-test: test-tools

test-tools: swift-mk-bin
	@SWIFT_TEST_CMD='"$(SWIFT_MK_BIN)" toolchain swiftpm test --package-path Tools --filter ServiceProbeTests' "$(SWIFT_MK_BIN)" test

list-tests: swift-mk-bin
	@SWIFT_TEST_CMD='swift test $(LMD_MAINTENANCE_SWIFTPM_ARGS) list --skip-build --disable-swift-testing' "$(SWIFT_MK_BIN)" test

maintenance-build: swift-mk-bin
	@$(MAKE) build SWIFT_BUILD_CMD='swift build $(LMD_MAINTENANCE_SWIFTPM_ARGS) --package-path "$(LMD_MAINTENANCE_ROOT)/Tools" --product lmd-maintenance'

maintenance-test: swift-mk-bin
	@SWIFT_TEST_CMD='swift test $(LMD_MAINTENANCE_SWIFTPM_ARGS) --package-path Tools --filter "$(LMD_MAINTENANCE_TEST_FILTER)"' "$(SWIFT_MK_BIN)" test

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

smoke:
	@$(LMD_DEV) smoke

video-smoke:
	@$(LMD_DEV) video-smoke

snapshot-update:
	@$(LMD_DEV) snapshot-update

tui-qa:
	@$(LMD_DEV) tui-qa $(TARGET)

log-smoke:
	@$(LMD_DEV) log-smoke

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
