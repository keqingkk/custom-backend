cmake_minimum_required(VERSION 3.20)
project(custom_cpu LANGUAGES C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml" CACHE PATH "GGML source tree")
set(LLAMA_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/build" CACHE PATH "Shared llama.cpp build")
find_library(GGML_BASE_LIBRARY NAMES ggml-base
    PATHS "${LLAMA_BUILD_DIR}/ggml/src" "${LLAMA_BUILD_DIR}/bin"
    NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIBRARY NAMES ggml
    PATHS "${LLAMA_BUILD_DIR}/ggml/src" "${LLAMA_BUILD_DIR}/bin"
    NO_DEFAULT_PATH REQUIRED)

set(plugin_includes "${CMAKE_CURRENT_SOURCE_DIR}/api" "${CMAKE_CURRENT_SOURCE_DIR}")
add_library(plugin_deps INTERFACE)
target_include_directories(plugin_deps INTERFACE
    ${plugin_includes} "${GGML_DIR}/include" "${GGML_DIR}/src")
target_compile_definitions(plugin_deps INTERFACE GGML_SHARED)
if(MINGW)
    # Avoid passing a non-ASCII Windows home directory through cmd.exe to ld.
    get_filename_component(lib_dir "${GGML_BASE_LIBRARY}" DIRECTORY)
    file(RELATIVE_PATH lib_dir_rel "${CMAKE_BINARY_DIR}" "${lib_dir}")
    target_link_options(plugin_deps INTERFACE "-L${lib_dir_rel}")
    target_link_libraries(plugin_deps INTERFACE ggml-base)
    set_property(TARGET plugin_deps PROPERTY INTERFACE_LINK_DEPENDS "${GGML_BASE_LIBRARY}")
else()
    target_link_libraries(plugin_deps INTERFACE "${GGML_BASE_LIBRARY}")
endif()
if(MSVC)
    target_compile_options(plugin_deps INTERFACE /utf-8)
endif()

# Keep plugin paths independent of the generator's configuration subdirectory.
set(output_dir "$<1:${CMAKE_BINARY_DIR}/bin>")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/bin/operators" "${CMAKE_BINARY_DIR}/bin/threadpools"
                    "${CMAKE_BINARY_DIR}/bin/fusions" "${CMAKE_BINARY_DIR}/bin/allocators"
                    "${CMAKE_BINARY_DIR}/bin/layouts")
add_library(backend_deps INTERFACE)
target_link_libraries(backend_deps INTERFACE plugin_deps)
if(MINGW)
    target_link_libraries(backend_deps INTERFACE ggml)
    set_property(TARGET backend_deps PROPERTY INTERFACE_LINK_DEPENDS "${GGML_LIBRARY}")
else()
    target_link_libraries(backend_deps INTERFACE "${GGML_LIBRARY}")
endif()
find_package(Threads REQUIRED)
add_library(ggml-custom MODULE
    src/backend.cpp
    src/loader.cpp
    src/graph_executor.cpp
    src/fusion.cpp
    src/allocator.cpp
    src/layout.cpp)
target_link_libraries(ggml-custom PRIVATE backend_deps Threads::Threads ${CMAKE_DL_LIBS})
target_compile_definitions(ggml-custom PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD
    GGML_BACKEND_SHARED CUSTOM_OP_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")
set_target_properties(ggml-custom PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}")

# Ordinary and fused operators share one ABI. The directory specifies the
# expected pattern length and is preserved in the runtime layout.
function(add_custom_operator directory name)
    set(source "${directory}/${name}")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source}.c")
        add_library(${name} MODULE "${source}.c")
    else()
        add_library(${name} MODULE "${source}.cpp")
    endif()
    target_link_libraries(${name} PRIVATE plugin_deps)
    target_compile_definitions(${name} PRIVATE CUSTOM_OPERATOR_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}/${directory}")
endfunction()

# Keep local pools outside bin until the matching CPU bridge is installed.
function(add_custom_threadpool name)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/threadpools/${name}.c")
        add_library(${name} MODULE threadpools/${name}.c)
    else()
        add_library(${name} MODULE threadpools/${name}.cpp)
    endif()
    target_include_directories(${name} PRIVATE ${plugin_includes})
    target_link_libraries(${name} PRIVATE Threads::Threads)
    target_compile_definitions(${name} PRIVATE CUSTOM_THREADPOOL_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/threadpools>")
endfunction()

set(CUSTOM_BACKEND_THREADPOOL "" CACHE STRING "Local thread pool source name in threadpools/ (without extension)")
if(CUSTOM_BACKEND_THREADPOOL)
    add_custom_threadpool("${CUSTOM_BACKEND_THREADPOOL}")
endif()

function(add_custom_allocator name)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/allocators/${name}.c")
        add_library(${name} MODULE allocators/${name}.c)
    else()
        add_library(${name} MODULE allocators/${name}.cpp)
    endif()
    target_include_directories(${name} PRIVATE ${plugin_includes})
    target_compile_definitions(${name} PRIVATE CUSTOM_ALLOCATOR_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}/allocators")
endfunction()

set(CUSTOM_BACKEND_ALLOCATOR "" CACHE STRING "Allocator source name in allocators/ (without extension)")
if(CUSTOM_BACKEND_ALLOCATOR)
    add_custom_allocator("${CUSTOM_BACKEND_ALLOCATOR}")
endif()

option(CUSTOM_BACKEND_BUILD_EXAMPLES "Build the ArgMax and RMSNorm operator examples" OFF)
option(BUILD_TESTING "Build framework tests and their example plugins" OFF)
set(CUSTOM_BACKEND_OPERATORS "" CACHE STRING "Single-node sources in operators/ (names without extensions)")
set(CUSTOM_BACKEND_FUSIONS "" CACHE STRING "Multi-node sources in fusions/ (names without extensions)")
set(CUSTOM_BACKEND_LAYOUTS "" CACHE STRING "Weight layouts in layouts/ (names without extensions)")
foreach(name IN LISTS CUSTOM_BACKEND_LAYOUTS)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/layouts/${name}.c")
        add_library(layout-${name} MODULE layouts/${name}.c)
    else()
        add_library(layout-${name} MODULE layouts/${name}.cpp)
    endif()
    target_link_libraries(layout-${name} PRIVATE plugin_deps)
    target_compile_definitions(layout-${name} PRIVATE CUSTOM_LAYOUT_BUILD)
    set_target_properties(layout-${name} PROPERTIES PREFIX "" OUTPUT_NAME "${name}"
        LIBRARY_OUTPUT_DIRECTORY "${output_dir}/layouts")
endforeach()
set(single_names ${CUSTOM_BACKEND_OPERATORS})
if(CUSTOM_BACKEND_BUILD_EXAMPLES OR BUILD_TESTING)
    list(APPEND single_names argmax rms_norm)
endif()
list(REMOVE_DUPLICATES single_names)
foreach(name IN LISTS single_names)
    add_custom_operator(operators "${name}")
endforeach()
foreach(name IN LISTS CUSTOM_BACKEND_FUSIONS)
    add_custom_operator(fusions "${name}")
endforeach()

if(BUILD_TESTING)
    enable_testing()
    target_compile_definitions(ggml-custom PRIVATE CUSTOM_CPU_TESTING)
    set(TEST_THREADPOOL "" CACHE FILEPATH "Optional thread pool module to run against a bridge-enabled CPU")
    set(TEST_MUL_MAT "" CACHE FILEPATH "Optional MUL_MAT operator for mixed subgraph tests")
    set(TEST_CONV_TRANSPOSE_1D "" CACHE FILEPATH "Optional CONV_TRANSPOSE_1D operator for the workspace regression test")
    add_executable(test-task-ranges tests/task_ranges.cpp)
    target_link_libraries(test-task-ranges PRIVATE plugin_deps)
    add_test(NAME task_ranges COMMAND test-task-ranges)
    if(TARGET layout-interleave AND TARGET interleave_mul AND TARGET norm_mul)
        add_executable(test-layout-smoke tests/layout_smoke.cpp)
        target_link_libraries(test-layout-smoke PRIVATE backend_deps)
        add_test(NAME layout_smoke COMMAND "${CMAKE_COMMAND}"
            "-DTEST=$<TARGET_FILE:test-layout-smoke>" "-DLLAMA_BIN=${LLAMA_BUILD_DIR}/bin"
            "-DBACKEND=$<TARGET_FILE:ggml-custom>" "-DLAYOUT=$<TARGET_FILE:layout-interleave>"
            "-DOPERATOR=$<TARGET_FILE:interleave_mul>" "-DFUSION=$<TARGET_FILE:norm_mul>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/layout_smoke.cmake")
        set_tests_properties(layout_smoke PROPERTIES TIMEOUT 60)
    endif()
    add_executable(test-native-graph tests/native_graph.cpp)
    target_link_libraries(test-native-graph PRIVATE backend_deps)
    add_library(failing-sqr MODULE tests/failing_sqr.cpp)
    target_link_libraries(failing-sqr PRIVATE plugin_deps Threads::Threads)
    target_compile_definitions(failing-sqr PRIVATE CUSTOM_OPERATOR_BUILD)
    set_target_properties(failing-sqr PROPERTIES PREFIX "")
    foreach(probe IN ITEMS fusion-pair fusion-chain)
        add_library(${probe} MODULE tests/fusion_probe.cpp)
        target_link_libraries(${probe} PRIVATE plugin_deps)
        target_compile_definitions(${probe} PRIVATE CUSTOM_OPERATOR_BUILD)
        set_target_properties(${probe} PROPERTIES PREFIX "")
    endforeach()
    target_compile_definitions(fusion-chain PRIVATE TEST_FUSION_CHAIN)
    function(add_graph_check name pool)
        add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}"
            "-DTEST=$<TARGET_FILE:test-native-graph>" "-DLLAMA_BIN=${LLAMA_BUILD_DIR}/bin"
            "-DBACKEND=$<TARGET_FILE:ggml-custom>" "-DFAILURE=$<TARGET_FILE:failing-sqr>"
            "-DARGMAX=$<TARGET_FILE:argmax>" "-DRMS_NORM=$<TARGET_FILE:rms_norm>"
            "-DTHREADPOOL=${pool}" "-DCONV_TRANSPOSE_1D=${TEST_CONV_TRANSPOSE_1D}"
            "-DMUL_MAT=${TEST_MUL_MAT}"
            "-DPAIR=$<TARGET_FILE:fusion-pair>" "-DCHAIN=$<TARGET_FILE:fusion-chain>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_graph.cmake")
        set_tests_properties(${name} PROPERTIES TIMEOUT 60)
    endfunction()
    add_graph_check(native_graph "")
    if(TEST_THREADPOOL)
        add_graph_check(threadpool_plugin "${TEST_THREADPOOL}")
    endif()
    set(TEST_OPS "${LLAMA_BUILD_DIR}/bin/test-backend-ops${CMAKE_EXECUTABLE_SUFFIX}")
    if(EXISTS "${TEST_OPS}")
        add_test(NAME argmax COMMAND "${TEST_OPS}" test -b CustomCPU -o ARGMAX)
        add_test(NAME rms_norm COMMAND "${TEST_OPS}" test -b CustomCPU -o RMS_NORM)
        set_tests_properties(argmax rms_norm PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:ggml-custom>"
            ENVIRONMENT "GGML_BACKEND_PATH=./$<TARGET_FILE_NAME:ggml-custom>" TIMEOUT 60)
    endif()
endif()
