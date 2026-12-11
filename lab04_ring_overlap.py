import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from common import *

require_size(8)
print_identity()

N = 2_000_000

original = np.full(
    N, (S % 97) + rank * 0.5,
    dtype=np.float64
)

rng = np.random.default_rng(S + rank)

matrix = rng.random((1024, 1024))
vector = rng.random(1024)

destination = (rank + 1) % size
source = (rank - 1) % size


def local_compute():
    result = 0.0

    for _ in range(20):
        result += float(np.dot(matrix @ vector, vector))

    return result


def benchmark(overlap):
    current = original.copy()
    incoming = np.empty_like(current)

    comm.Barrier()
    start = MPI.Wtime()

    checksum = 0.0

    for hop in range(size):
        requests = [
            comm.Irecv(incoming, source=source, tag=hop),
            comm.Isend(current, dest=destination, tag=hop)
        ]

        if overlap:
            checksum += local_compute()
            MPI.Request.Waitall(requests)
        else:
            MPI.Request.Waitall(requests)
            checksum += local_compute()

        current, incoming = incoming, current

    elapsed = MPI.Wtime() - start

    assert np.allclose(current, original)

    elapsed = comm.allreduce(elapsed, op=MPI.MAX)

    return elapsed, checksum


serialized, check1 = benchmark(False)
overlapped, check2 = benchmark(True)

assert np.isclose(check1, check2)

if rank == 0:
    print(f"Serialized: {serialized:.6f} s")
    print(f"Overlapped: {overlapped:.6f} s")
    print(f"Speedup: {serialized / overlapped:.4f}x")
    print("Ring identity verification: PASSED")