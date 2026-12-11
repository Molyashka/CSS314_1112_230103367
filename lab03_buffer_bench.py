"""
Compare pickle serialization with direct MPI buffers.

Non-contiguous NumPy slices must be packed into
contiguous memory before direct buffer broadcasting.
"""

import numpy as np
from common import *

require_size(4)
print_identity()

shape = (4096, 4096)

if rank == 0:
    matrix = np.random.default_rng(S).random(shape)
else:
    matrix = np.empty(shape, dtype=np.float64)

results = {}

for mode in ("bcast", "Bcast"):
    timings = []

    for iteration in range(17):
        comm.Barrier()
        start = MPI.Wtime()

        if mode == "bcast":
            received = comm.bcast(
                matrix if rank == 0 else None,
                root=0
            )
        else:
            comm.Bcast(matrix, root=0)
            received = matrix

        elapsed = MPI.Wtime() - start
        elapsed = comm.allreduce(elapsed, op=MPI.MAX)

        assert received.shape == shape

        if iteration >= 2:
            timings.append(elapsed)

    results[mode] = np.mean(timings)

if rank == 0:
    print("\nBROADCAST BENCHMARK")
    for mode, elapsed in results.items():
        print(f"{mode}: {elapsed:.6f} seconds")

    print(
        "Speedup:",
        results["bcast"] / results["Bcast"]
    )

view = matrix[:, ::2]

print(
    f"Rank {rank}: contiguous="
    f"{view.flags.c_contiguous}"
)

try:
    comm.Bcast(view, root=0)
    error = "No exception raised"
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"

errors = comm.gather(error, root=0)

if rank == 0:
    for r, message in enumerate(errors):
        print(f"Rank {r}: {message}")

packed = np.ascontiguousarray(view)
comm.Bcast(packed, root=0)

assert np.array_equal(packed, matrix[:, ::2])

if rank == 0:
    print("Contiguous buffer verification: PASSED")