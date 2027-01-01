# The KV memory: the page pool and its rules (header only), the prefix cache with its tiers in host memory and on disk,
# and the copies between it and the cards.
add_library(b70_mqb_mnemosyne STATIC mqb_copier.cc mqb_mnemosyne.cc prefix_cache.cc prefix_disk.cc)
target_include_directories(b70_mqb_mnemosyne PUBLIC ${CMAKE_SOURCE_DIR}/src)
