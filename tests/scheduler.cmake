# Exercise discovery without changing the user's deployed plugins.
set(dir "${CMAKE_CURRENT_BINARY_DIR}/scheduler-check")
file(COPY "${BACKEND}" DESTINATION "${dir}")
file(COPY "${ARGMAX}" "${RMS_NORM}" DESTINATION "${dir}/operators")
file(COPY "${SCHEDULER}" DESTINATION "${dir}/schedulers")
get_filename_component(module "${BACKEND}" NAME)
set(ENV{GGML_BACKEND_PATH} "./${module}")
execute_process(COMMAND "${TEST_OPS}" test -b CustomCPU -o ARGMAX,RMS_NORM
    WORKING_DIRECTORY "${dir}" RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE log)
# A successful fallback to native execution would mask a broken plugin.
if(NOT status STREQUAL "0" OR NOT log MATCHES "CustomCPU: scheduler=plugin "
   OR NOT log MATCHES "ARGMAX\\(" OR NOT log MATCHES "RMS_NORM\\(")
    message(FATAL_ERROR "Scheduler plugin test failed (${status})\n${log}")
endif()
