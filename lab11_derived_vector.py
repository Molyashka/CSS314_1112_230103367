import hashlib
import numpy as np
from common import *

require_size(2)
print_identity()

ROWS = 1000
COLS = 1000

column = S % COLS

datatype = MPI.DOUBLE.Create_vector(
    ROWS,
    1,
    COLS
)

datatype.Commit()

try:
    if rank == 0:
        matrix = np.random.default_rng(S).random(
            (ROWS, COLS)
        )

        flat = matrix.ravel()

        assert np.shares_memory(flat, matrix)

        comm.Send(
            [flat[column:], 1, datatype],
            dest=1,
            tag=10
        )

        checksum = hashlib.sha256()

        for r in range(ROWS):
            checksum.update(matrix[r, column].tobytes())

        comm.send(
            checksum.hexdigest(),
            dest=1,
            tag=11
        )

        print("Column index:", column)

    else:
        received = np.empty(ROWS, dtype=np.float64)

        comm.Recv(
            received,
            source=0,
            tag=10
        )

        expected_hash = comm.recv(
            source=0,
            tag=11
        )

        actual_hash = hashlib.sha256(
            received.tobytes()
        ).hexdigest()

        assert actual_hash == expected_hash

        print("Received elements:", received.size)
        print("Checksum:", actual_hash)
        print("Bit-for-bit verification: PASSED")

finally:
    datatype.Free()

comm.Barrier()

if rank == 0:
    print("Derived datatype released.")