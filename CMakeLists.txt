cmake_minimum_required(VERSION 3.20)
project(custom_cpu LANGUAGES CXX)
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
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/bin/schedulers")
add_library(ggml-custom MODULE backend.cpp loader.cpp native_scheduler.cpp)
target_link_libraries(ggml-custom PRIVATE plugin_deps ${CMAKE_DL_LIBS})
if(MINGW)
    target_link_libraries(ggml-custom PRIVATE ggml)
    set_property(TARGET ggml-custom APPEND PROPERTY LINK_DEPENDS "${GGML_LIBRARY}")
else()
    target_link_libraries(ggml-custom PRIVATE "${GGML_LIBRARY}")
endif()
target_compile_definitions(ggml-custom PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD
    GGML_BACKEND_SHARED CUSTOM_OP_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")
set_target_properties(ggml-custom PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}")

function(add_custom_operator name)
    add_library(${name} MODULE operators/${name}.cpp)
    target_link_libraries(${name} PRIVATE plugin_deps)
    target_compile_definitions(${name} PRIVATE CUSTOM_OP_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${output_dir}/operators")
endfunction()

add_custom_operator(argmax)
add_custom_operator(rms_norm)

# Build the sample separately from the scanned directory. Installing it is opt-in.
find_package(Threads REQUIRED)
function(add_custom_scheduler name)
    add_library(${name} MODULE schedulers/${name}.cpp)
    target_link_libraries(${name} PRIVATE plugin_deps Threads::Threads)
    target_compile_definitions(${name} PRIVATE CUSTOM_SCHEDULER_BUILD)
    set_target_properties(${name} PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/examples>")
endfunction()
add_custom_scheduler(scheduler)

set(TEST_OPS "${LLAMA_BUILD_DIR}/bin/test-backend-ops${CMAKE_EXECUTABLE_SUFFIX}")
if(EXISTS "${TEST_OPS}")
    enable_testing()
    add_executable(test-task-ranges tests/task_ranges.cpp)
    target_link_libraries(test-task-ranges PRIVATE plugin_deps)
    add_test(NAME task_ranges COMMAND test-task-ranges)
    add_test(NAME argmax COMMAND "${TEST_OPS}" test -b CustomCPU -o ARGMAX)
    add_test(NAME rms_norm COMMAND "${TEST_OPS}" test -b CustomCPU -o RMS_NORM)
    set_tests_properties(argmax rms_norm PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:ggml-custom>"
        ENVIRONMENT "GGML_BACKEND_PATH=./$<TARGET_FILE_NAME:ggml-custom>")
    add_test(NAME scheduler_plugin COMMAND "${CMAKE_COMMAND}"
        "-DTEST_OPS=${TEST_OPS}" "-DBACKEND=$<TARGET_FILE:ggml-custom>"
        "-DARGMAX=$<TARGET_FILE:argmax>" "-DRMS_NORM=$<TARGET_FILE:rms_norm>"
        "-DSCHEDULER=$<TARGET_FILE:scheduler>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/scheduler.cmake")
    set_tests_properties(argmax rms_norm scheduler_plugin PROPERTIES TIMEOUT 60)
endif()
