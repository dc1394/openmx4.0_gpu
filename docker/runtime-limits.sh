# Sourced by the application entrypoints. Warn before MPI_Init, when a
# transport failure may otherwise look like an unrelated segmentation fault.
openmx_check_limits() {
    # Available space matters on reused and shared mounts.
    available_kib=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}')
    case "$available_kib" in
        ''|*[!0-9]*) ;;
        *)
            if [ "$available_kib" -lt 1048576 ]; then
                echo "WARNING: /dev/shm has only $((available_kib / 1024)) MiB free. MPI startup can fail with multiple ranks. Use docker run --shm-size=4gb for a larger shared-memory mount." >&2
            fi ;;
    esac
    # Raise only the soft limit. If the hard limit is finite, try that
    # ceiling before recommending a change to the container configuration.
    hard=$(ulimit -H -s 2>/dev/null || true)
    if [ -n "$hard" ]; then ulimit -S -s "$hard" 2>/dev/null || true; fi
    soft=$(ulimit -S -s 2>/dev/null || true)
    case "$soft" in
        ''|*[!0-9]*) ;;
        *)
            if [ "$soft" -le 8192 ]; then
                echo "WARNING: process stack is limited to $soft KiB. Large jobs can exhaust it. Use docker run --ulimit stack=-1:-1 if permitted." >&2
            fi ;;
    esac
}
openmx_check_limits
