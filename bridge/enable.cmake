# Pass this file to the llama.cpp configure step via CMAKE_PROJECT_INCLUDE.
# Defer until all CPU target sources and options have been collected.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR OR NOT PROJECT_NAME STREQUAL "llama.cpp")
    return()
endif()
include_guard(GLOBAL)

function(custom_enable_cpu_bridge)
    if(NOT TARGET ggml-cpu OR NOT GGML_BACKEND_DL OR GGML_CPU_ALL_VARIANTS)
        message(FATAL_ERROR "CustomCPU needs a single dynamic ggml-cpu target (GGML_BACKEND_DL=ON, GGML_CPU_ALL_VARIANTS=OFF)")
    endif()
    if(GGML_OPENMP_ENABLED)
        message(FATAL_ERROR "CustomCPU external thread pools require GGML_OPENMP=OFF")
    endif()
    get_target_property(cpu_dir ggml-cpu SOURCE_DIR)
    get_target_property(sources ggml-cpu SOURCES)
    list(FILTER sources INCLUDE REGEX "(^|/)ggml-cpu/ggml-cpu[.]c$")
    list(LENGTH sources count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "Cannot identify the ggml-cpu.c translation unit. Check the GGML version.")
    endif()
    get_filename_component(cpu_source "${sources}" ABSOLUTE BASE_DIR "${cpu_dir}")
    # Keep all upstream include paths, flags, exports and other CPU sources.
    set_source_files_properties("${cpu_source}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
    # An external source makes Ninja embed its absolute path in the object name.
    # MinGW's assembler cannot open that path under a non-ASCII checkout.
    get_target_property(cpu_build_dir ggml-cpu BINARY_DIR)
    set(wrapper "${cpu_build_dir}/custom_cpu_bridge.c")
    configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cpu_bridge.c" "${wrapper}" COPYONLY)
    target_include_directories(ggml-cpu PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    target_sources(ggml-cpu PRIVATE "${wrapper}")
    message(STATUS "CustomCPU thread pool bridge enabled for ggml-cpu")
endfunction()

cmake_language(DEFER CALL custom_enable_cpu_bridge)
