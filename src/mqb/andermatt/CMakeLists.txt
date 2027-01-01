# The rounds of all requests on one copy of a model: prices, plan, prompt calls, drafts, what each request keeps.
# Host only: the cards, the drafters and the prompt pass are interfaces (parts.h).
add_library(b70_mqb_andermatt STATIC book.cc copy.cc planner.cc reader.cc round.cc prompt_lookup.cc)
target_include_directories(b70_mqb_andermatt PUBLIC ${CMAKE_SOURCE_DIR}/src)
# Which decode lists a copy records, for the models' plug-ins. Host only.
add_library(b70_mqb_lists STATIC lists.cc)
target_link_libraries(b70_mqb_lists PUBLIC b70_model)
b70_target_kernel_dir(b70_mqb_lists)
