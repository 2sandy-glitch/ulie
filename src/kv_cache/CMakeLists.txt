# ulie::kv_cache: paged KV bookkeeping (T12): block pool with ref counts and LRU lists, block
# tables with copy-on-write, the versioned block hash (D30), staged diffs (D28) and the CSR page
# table export. Device-neutral: no tensor memory and no byte offsets here (D30).
# Design: docs/design/modules/kv-cache.md.
ulie_add_module(kv_cache SOURCES
  hashing/siphash.cpp
  hashing/block_hash.cpp
  blocks/block_list.cpp
  blocks/block_pool.cpp
  blocks/block_table.cpp
  blocks/block_table_diff.cpp
  page_table/csr_page_table.cpp
  kv_manager.cpp
  DEPENDS ulie::core)
# Other modules include these headers as "kv_cache/<name>.h".
target_include_directories(ulie_kv_cache PUBLIC "${PROJECT_SOURCE_DIR}/src")
