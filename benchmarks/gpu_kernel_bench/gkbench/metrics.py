def logical_bytes(m, n, element_size=2, reads=1, writes=1):
    if min(m, n, element_size, reads, writes) <= 0:
        raise ValueError("dimensions and byte counts must be positive")
    return m * n * element_size * (reads + writes)

def effective_bandwidth_gbs(m, n, latency_ms, element_size=2):
    if latency_ms <= 0:
        raise ValueError("latency_ms must be positive")
    return logical_bytes(m, n, element_size) / (latency_ms * 1e-3) / 1e9
