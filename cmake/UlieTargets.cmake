# ulie_add_module(<name> SOURCES <files...> [DEPENDS <targets...>])
# Creates static library ulie_<name> with alias ulie::<name>, the public include/ directory,
# ULIE warnings and sanitizers. DEPENDS are linked PUBLIC.

function(ulie_add_module name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;DEPENDS")
  if(NOT arg_SOURCES)
    message(FATAL_ERROR "ulie_add_module(${name}): SOURCES is required")
  endif()
  set(target ulie_${name})
  add_library(${target} STATIC ${arg_SOURCES})
  add_library(ulie::${name} ALIAS ${target})
  target_include_directories(${target}
    PUBLIC "${PROJECT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  if(arg_DEPENDS)
    target_link_libraries(${target} PUBLIC ${arg_DEPENDS})
  endif()
  ulie_set_warnings(${target})
  ulie_enable_sanitizers(${target})
endfunction()
