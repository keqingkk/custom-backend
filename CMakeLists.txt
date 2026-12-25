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

add_library(plugin_deps INTERFACE)
target_include_directories(plugin_deps INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${GGML_DIR}/include" "${GGML_DIR}/src")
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
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/bin/operators" "${CMAKE_BINARY_DIR}/bin/schedulers")
add_library(backend_deps INTERFACE)
target_link_libraries(backend_deps INTERFACE plugin_deps)
if(MINGW)
    target_link_libraries(backend_deps INTERFACE ggml)
    set_property(TARGET backend_deps PROPERTY INTERFACE_LINK_DEPENDS "${GGML_LIBRARY}")
else()
    target_link_libraries(backend_deps INTERFACE "${GGML_LIBRARY}")
endif()
add_library(ggml-custom MODULE backend.cpp loader.cpp native_scheduler.cpp)
target_link_libraries(ggml-custom PRIVATE backend_deps ${CMAKE_DL_LIBS})
target_compile_definitions(ggml-custom PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD
    GGML_BACKEND_SHARED CUSTOM_OP_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")
set_target_properties(ggml-custom PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}")

function(add_custom_operator name)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/operators/${name}.c")
        add_library(${name} MODULE operators/${name}.c)
    else()
        add_library(${name} MODULE operators/${name}.cpp)
    endif()
    target_link_libraries(${name} PRIVATE plugin_deps)
    target_compile_definitions(${name} PRIVATE CUSTOM_OP_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}/operators")
endfunction()

# Keep scheduler deployment explicit since it changes the dispatch mode.
function(add_custom_scheduler name)
    find_package(Threads REQUIRED)
    add_library(${name} MODULE schedulers/${name}.cpp)
    target_link_libraries(${name} PRIVATE plugin_deps Threads::Threads)
    target_compile_definitions(${name} PRIVATE CUSTOM_SCHEDULER_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/schedulers>")
endfunction()

option(CUSTOM_BACKEND_BUILD_EXAMPLES "Build the two plugin API examples" OFF)
option(BUILD_TESTING "Build framework tests and their example plugins" OFF)
if(CUSTOM_BACKEND_BUILD_EXAMPLES OR BUILD_TESTING)
    add_custom_operator(argmax)
    add_custom_operator(rms_norm)
endif()

if(BUILD_TESTING)
    enable_testing()
    find_package(Threads REQUIRED)
    set(TEST_SCHEDULER "" CACHE FILEPATH "Optional scheduler module for integration tests")
    set(TEST_CONV_TRANSPOSE_1D "" CACHE FILEPATH "Optional CPU kernel module for the workspace regression test")
    add_executable(test-task-ranges tests/task_ranges.cpp)
    target_link_libraries(test-task-ranges PRIVATE plugin_deps)
    add_test(NAME task_ranges COMMAND test-task-ranges)
    add_executable(test-native-graph tests/native_graph.cpp)
    target_link_libraries(test-native-graph PRIVATE backend_deps)
    add_library(failing-sqr MODULE tests/failing_sqr.cpp)
    target_link_libraries(failing-sqr PRIVATE plugin_deps Threads::Threads)
    target_compile_definitions(failing-sqr PRIVATE CUSTOM_OP_BUILD)
    set_target_properties(failing-sqr PROPERTIES PREFIX "")
    add_test(NAME native_graph COMMAND "${CMAKE_COMMAND}"
        "-DTEST=$<TARGET_FILE:test-native-graph>" "-DLLAMA_BIN=${LLAMA_BUILD_DIR}/bin"
        "-DBACKEND=$<TARGET_FILE:ggml-custom>" "-DFAILURE=$<TARGET_FILE:failing-sqr>"
        "-DARGMAX=$<TARGET_FILE:argmax>" "-DRMS_NORM=$<TARGET_FILE:rms_norm>"
        "-DCONV_TRANSPOSE_1D=${TEST_CONV_TRANSPOSE_1D}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_graph.cmake")
    set_tests_properties(native_graph PROPERTIES TIMEOUT 60)
    set(TEST_OPS "${LLAMA_BUILD_DIR}/bin/test-backend-ops${CMAKE_EXECUTABLE_SUFFIX}")
    if(EXISTS "${TEST_OPS}")
        add_test(NAME argmax COMMAND "${TEST_OPS}" test -b CustomCPU -o ARGMAX)
        add_test(NAME rms_norm COMMAND "${TEST_OPS}" test -b CustomCPU -o RMS_NORM)
        set_tests_properties(argmax rms_norm PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:ggml-custom>"
            ENVIRONMENT "GGML_BACKEND_PATH=./$<TARGET_FILE_NAME:ggml-custom>" TIMEOUT 60)
        if(TEST_SCHEDULER)
            add_test(NAME scheduler_plugin COMMAND "${CMAKE_COMMAND}"
                "-DTEST_OPS=${TEST_OPS}" "-DBACKEND=$<TARGET_FILE:ggml-custom>"
                "-DARGMAX=$<TARGET_FILE:argmax>" "-DRMS_NORM=$<TARGET_FILE:rms_norm>"
                "-DSCHEDULER=${TEST_SCHEDULER}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/scheduler.cmake")
            set_tests_properties(scheduler_plugin PROPERTIES TIMEOUT 60)
        endif()
    endif()
endif()
