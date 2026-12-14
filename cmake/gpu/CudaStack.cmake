# The stack requirement is known only after linking. Link a probe using
# the default once, then compile only device initialization with the
# measured limit. Failed scans cannot publish an unverified executable.
set(_init "${_native}/set_cuda_default_device_from_local_rank.c")
add_executable(openmx_stack_probe "${_init}" $<TARGET_OBJECTS:openmx_main> ${_object_files})
target_link_libraries(openmx_stack_probe PRIVATE openmx_compilation)
target_compile_options(openmx_stack_probe PRIVATE ${_accelerator} ${_warnings} -O3)
openmx_link_program(openmx_stack_probe)
set(_stack_header "${CMAKE_CURRENT_BINARY_DIR}/openmx_gpu_stack.h")
set(_scan "${CMAKE_SOURCE_DIR}/tools/cuda_kernel_stack.py")
add_custom_command(OUTPUT "${_stack_header}"
  COMMAND "${Python3_EXECUTABLE}" "${_scan}" --tool "${CUOBJDUMP}"
    --binary "$<TARGET_FILE:openmx_stack_probe>" --output "${_stack_header}"
    $<TARGET_OBJECTS:openmx_main> ${_object_files}
  DEPENDS openmx_stack_probe "${_scan}" "${CUOBJDUMP}"
  COMMAND_EXPAND_LISTS VERBATIM)
add_library(openmx_cuda_init OBJECT "${_init}" "${_stack_header}")
target_compile_options(openmx_cuda_init PRIVATE ${_accelerator} ${_warnings} -O3 -include "${_stack_header}")
target_link_libraries(openmx_cuda_init PRIVATE openmx_compilation)
list(APPEND _object_files "$<TARGET_OBJECTS:openmx_cuda_init>")
