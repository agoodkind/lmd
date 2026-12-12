# Make runs Swift only when a patch, the catalog or the preparation tool changes.
# Directory timestamps also detect deleted patches.
PATCH_STAMP := Products/Patched/inputs
PATCH_INPUTS := patches/manifest.json patches $(wildcard patches/*/ patches/*/*.patch)
PATCH_PACKAGES := $(addprefix Products/Patched/SwiftLM/,\
  Package.swift mlx-swift/Package.swift mlx-swift-lm/Package.swift)

.PHONY: prepare-sources
prepare-sources: $(PATCH_STAMP)

ifneq ($(filter-out $(wildcard $(PATCH_PACKAGES)),$(PATCH_PACKAGES)),)
.PHONY: missing-package
$(PATCH_STAMP): missing-package
endif

$(PATCH_STAMP): Tools/prepare-sources/main.swift $(PATCH_INPUTS)
	@swift Tools/prepare-sources/main.swift
