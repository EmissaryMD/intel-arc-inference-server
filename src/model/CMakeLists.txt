# The model description as data - no device, no I/O, no library dependency.
add_library(b70_model STATIC qwen38/qwen35.cc qwen38/desc.cc)
target_include_directories(b70_model PUBLIC ${CMAKE_SOURCE_DIR}/src)


# --- Qwen3.8-Flash-Next (qwen4_exp) ----------------------------------------------------
# The family as data, BESIDE qwen3_5: its own table, sharing GemvShape /
# WeightKind / Fuse (mqb/blocks/weights.h). Host only.
add_library(b70_qwen4exp_model STATIC ${CMAKE_SOURCE_DIR}/src/model/qwen4/qwen4exp.cc)
target_include_directories(b70_qwen4exp_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4exp_model PUBLIC b70_model)

# --- the DFlash / DFlash 2 drafter -----------------------------------------
# The drafter's config as data and its checks against the target it drafts for (mqb/speculation/kinds/dflash/dflash.h). Host only.
add_library(b70_dflash_model STATIC ${CMAKE_SOURCE_DIR}/src/mqb/speculation/kinds/dflash/dflash.cc)
target_include_directories(b70_dflash_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_dflash_model PUBLIC b70_model)

add_library(b70_inkling2_model STATIC ${CMAKE_SOURCE_DIR}/src/model/inkling2/inkling2.cc)
target_link_libraries(b70_inkling2_model PUBLIC b70_model)

# --- Muse Glimmer 1.5 ------------------------------------------------------------
# The text model as data (model/muse15/muse15.h): the release's config.json and qat_quantization_spec.json held to it. Host only.
add_library(b70_muse_model STATIC ${CMAKE_SOURCE_DIR}/src/model/muse15/muse15.cc)
target_include_directories(b70_muse_model PUBLIC ${CMAKE_SOURCE_DIR}/src)

# --- Mistral 5 Nano Preview --------------------------------------------------------
# The text model as data, read from the release's params.json (model/mistral5/mistral5.h). Host only.
add_library(b70_mistral5_model STATIC ${CMAKE_SOURCE_DIR}/src/model/mistral5/mistral5.cc)
target_include_directories(b70_mistral5_model PUBLIC ${CMAKE_SOURCE_DIR}/src)

# Static reflection (P2996, common/json_reflect.h): Qwen3.8, Flash-Next, Inkling 2 Mini, Muse Glimmer 1.5 and
# Mistral 5 hold their config to their descriptors, the DFlash drafter reads its widths into its own.
foreach(_t b70_model b70_qwen4exp_model b70_inkling2_model b70_muse_model b70_dflash_model
           b70_mistral5_model)
  target_compile_options(${_t} PRIVATE -freflection)
endforeach()

# --- LFM3 (d1-Omni-2B's text model) ------------------------------------------------
add_library(b70_lfm3_model STATIC ${CMAKE_SOURCE_DIR}/src/model/d1/lfm3.cc)
target_include_directories(b70_lfm3_model PUBLIC ${CMAKE_SOURCE_DIR}/src)


# Declarative model descriptors and checkpoint-header inspection (the more-models plan, item 2).
# Host-only; links the loader only for its snapshot/header readers, never opens a card or reads a weight payload.
add_library(b70_model_descriptor STATIC descriptor/schema.cc descriptor/mapping.cc descriptor/inspect.cc descriptor/suggest.cc)
target_include_directories(b70_model_descriptor PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_model_descriptor PUBLIC b70_mqb_loader)
target_compile_options(b70_model_descriptor PRIVATE -freflection)

# Mixed-precision role policy and resolution (the more-models plan, item 5). Host only.
add_library(b70_model_precision STATIC precision/policy.cc)
target_include_directories(b70_model_precision PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_model_precision PUBLIC b70_model_descriptor)
target_compile_options(b70_model_precision PRIVATE -freflection)

# The models a build holds, each behind the one interface a model plugs into (model_family.h): the programs and the
# components find a model here by its checkpoint.
add_library(b70_model_registry STATIC registry.cc)
target_include_directories(b70_model_registry PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_model_registry PUBLIC b70_model b70_mqb_chat PRIVATE b70_family_qwen38 b70_inkling2_family
                      b70_family_muse15 b70_qwen4_family b70_family_d1 b70_family_mistral5 b70_chat_formats)
# The plug-ins' own chat formats, for the registry and the host tests of them.
add_library(b70_chat_formats INTERFACE)
target_link_libraries(b70_chat_formats INTERFACE b70_muse15_chat b70_inkling2_chat b70_qwen4_chat b70_mistral5_chat)
add_subdirectory(qwen_vision)
add_subdirectory(muse15)
add_subdirectory(qwen38)
add_subdirectory(inkling2)
add_subdirectory(qwen4)
add_subdirectory(d1)
add_subdirectory(mistral5)
