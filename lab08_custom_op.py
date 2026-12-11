import numpy as np
from common import *

require_size(6)
print_identity()

K = 12

rng = np.random.default_rng(S + rank * 7919)
values = rng.random(50_000)


def top_k(array):
    unique = np.unique(array)
    return np.ascontiguousarray(unique[-K:])


def merge_top_k(invec, inoutvec, datatype):
    incoming = np.frombuffer(invec, dtype=np.float64)
    current = np.frombuffer(inoutvec, dtype=np.float64)

    for start in range(0, current.size, K):
        end = start + K

        merged = np.unique(
            np.concatenate([
                incoming[start:end],
                current[start:end]
            ])
        )

        current[start:end] = merged[-K:]


local_top = top_k(values)

datatype = MPI.DOUBLE.Create_contiguous(K)
datatype.Commit()

op = MPI.Op.Create(merge_top_k, commute=True)

result = np.empty(K, dtype=np.float64)

try:
    comm.Reduce(
        [local_top, 1, datatype],
        [result, 1, datatype] if rank == 0 else None,
        op=op,
        root=0
    )

    gathered = comm.gather(values, root=0)

    if rank == 0:
        reference = top_k(np.concatenate(gathered))

        np.testing.assert_array_equal(result, reference)

        print("Distributed Top-12:", result)
        print("Serial Top-12:", reference)
        print("Custom reduction verification: PASSED")

finally:
    op.Free()
    datatype.Free()

if rank == 0:
    print("MPI resources released.")