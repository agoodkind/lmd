# Prepare the local patched dependency packages under Products/Patched/SwiftLM.
# Make runs Tools/prepare-sources/main.swift only when patches/manifest.json,
# a patch file under patches/, or the preparation script changes, or when any
# generated Package.swift file is missing. Listing the patches directories as
# prerequisites detects deleted patch files through directory modification times.
PATCH_STAMP := Products/Patched/inputs
PATCH_INPUTS := Tools/prepare-sources/main.swift patches/manifest.json patches \
  $(wildcard patches/*/ patches/*/*.patch)
PATCH_PACKAGES := $(addprefix Products/Patched/SwiftLM/,\
  Package.swift mlx-swift/Package.swift mlx-swift-lm/Package.swift) \
  Products/Patched/mlx-audio-swift/Package.swift

.PHONY: prepare-sources
prepare-sources: $(PATCH_STAMP)

ifneq ($(filter-out $(wildcard $(PATCH_PACKAGES)),$(PATCH_PACKAGES)),)
.PHONY: missing-package
$(PATCH_STAMP): missing-package
else ifneq ($(wildcard $(PATCH_STAMP)),)
# Some Make versions compare timestamps in whole seconds. Use find to detect
# changes within the same second as the preparation stamp.
ifneq ($(shell find $(PATCH_INPUTS) -maxdepth 0 -newer $(PATCH_STAMP) -print -quit),)
.PHONY: newer-preparation-input
$(PATCH_STAMP): newer-preparation-input
endif
endif

$(PATCH_STAMP): $(PATCH_INPUTS)
	@swift Tools/prepare-sources/main.swift
