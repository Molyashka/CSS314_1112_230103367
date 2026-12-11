import os
import numpy as np
from common import *

require_size(4)
print_identity()

N = 25_000

filename = f"output_{S}.bin"

local = (
    S
    + rank * 100_000
    + np.arange(N, dtype=np.int64)
)

fh = MPI.File.Open(
    comm,
    filename,
    MPI.MODE_CREATE | MPI.MODE_WRONLY
)

try:
    fh.Set_size(size * N * 8)

    fh.Set_view(
        disp=rank * N * 8,
        etype=MPI.INT64_T,
        filetype=MPI.INT64_T
    )

    fh.Write_all(local)

finally:
    fh.Close()

comm.Barrier()

passed = True

if rank == 0:
    try:
        actual = np.fromfile(
            filename,
            dtype=np.int64
        )

        expected = np.concatenate([
            S + r * 100_000
            + np.arange(N, dtype=np.int64)
            for r in range(size)
        ])

        assert actual.size == 100_000

        np.testing.assert_array_equal(
            actual,
            expected
        )

        assert np.all(np.diff(actual) > 0)

        print("Elements:", actual.size)
        print("File size:", os.path.getsize(filename))
        print("First element:", actual[0])
        print("Last element:", actual[-1])
        print("MPI binary layout: PASSED")

    except Exception as exc:
        passed = False
        print("Verification failed:", exc)

    finally:
        if os.path.exists(filename):
            os.remove(filename)
            print("Binary file deleted.")

passed = comm.bcast(passed, root=0)

assert passed