# Never interpose COSTA's unprefixed ScaLAPACK wrappers. They also intercept
# internal vendor SVD redistribution calls and corrupt singular vectors.
function(openmx_solver_archives prefix output)
  set(${output}
    "${prefix}/lib/libelpa_openmp.a" -Wl,--start-group
    "${prefix}/lib/libcosma_prefixed_pxgemm.a" "${prefix}/lib/libcosma.a"
    "${prefix}/lib/libcosta_prefixed_scalapack.a" "${prefix}/lib/libcosta.a"
    "${prefix}/lib/libTiled-MM.a" -Wl,--end-group PARENT_SCOPE)
endfunction()
