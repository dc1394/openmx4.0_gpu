function(openmx_link_program target)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE C CUDA_RUNTIME_LIBRARY None
    BUILD_RPATH "$ORIGIN/lib;$ORIGIN/../lib;${_sdk_paths}")
  target_link_libraries(${target} PRIVATE openmx_gpu_runtime)
endfunction()
