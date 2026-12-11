"""
Faulty implementation:
1. Floor division discards remainder elements.
2. Local buffers must match individual rank counts.
3. MPI datatypes and NumPy memory layouts must agree.
"""

import numpy as np
from common import *

require_size(3, 5, 7)
print_identity()

L = 1000 + (S % 313)

quotient, remainder = divmod(L, size)

counts = [
    quotient + int(r < remainder)
    for r in range(size)
]

displs = [0] * size

for r in range(1, size):
    displs[r] = displs[r - 1] + counts[r - 1]

assert sum(counts) == L

if rank == 0:
    global_arr = np.random.default_rng(S).random(L)
    global_arr = np.ascontiguousarray(
        global_arr, dtype=np.float64
    )

    output = np.empty(L, dtype=np.float64)

    print("Length:", L)
    print("Counts:", counts)
    print("Displacements:", displs)
    print("Faulty implementation loses:", L % size)
else:
    global_arr = None
    output = None

local = np.empty(counts[rank], dtype=np.float64)

comm.Scatterv(
    [global_arr, counts, displs, MPI.DOUBLE]
    if rank == 0 else None,
    local,
    root=0
)

local = np.sin(local) + rank

comm.Gatherv(
    local,
    [output, counts, displs, MPI.DOUBLE]
    if rank == 0 else None,
    root=0
)

if rank == 0:
    reference = np.empty_like(global_arr)

    for r in range(size):
        start = displs[r]
        end = start + counts[r]

        reference[start:end] = (
            np.sin(global_arr[start:end]) + r
        )

    np.testing.assert_array_equal(output, reference)

    print("Maximum error:", np.max(abs(output - reference)))
    print("Scatterv/Gatherv verification: PASSED")