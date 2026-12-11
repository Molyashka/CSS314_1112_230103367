import os
import sys
import signal
import subprocess
import hashlib
import numpy as np


def worker(mode, n):
    from common import comm, rank, S
    from common import require_size, print_identity

    require_size(2)
    print_identity()

    peer = 1 - rank
    sendbuf = np.full(n, S + rank, dtype=np.int64)
    recvbuf = np.empty_like(sendbuf)

    comm.Barrier()

    if mode == "broken":
        comm.Send(sendbuf, dest=peer, tag=10)
        comm.Recv(recvbuf, source=peer, tag=10)
    else:
        comm.Sendrecv(
            sendbuf, dest=peer, sendtag=10,
            recvbuf=recvbuf, source=peer, recvtag=10
        )

    expected = np.full(n, S + peer, dtype=np.int64)

    actual_hash = hashlib.sha256(recvbuf.tobytes()).hexdigest()
    expected_hash = hashlib.sha256(expected.tobytes()).hexdigest()

    assert actual_hash == expected_hash
    print(f"Rank {rank}: checksum PASSED", flush=True)


def probe(mode, n):
    cmd = [
        "mpirun", "-np", "2",
        sys.executable, os.path.abspath(__file__),
        mode, str(n)
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True
    )

    try:
        output, _ = process.communicate(
            timeout=2 if mode == "broken" else 30
        )

        if process.returncode != 0:
            raise RuntimeError(output)

        print(output)
        return True

    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        print(output)
        return False


def main():
    low, high = 4, 20
    boundary = None

    while low <= high:
        mid = (low + high) // 2
        n = 2 ** mid
        success = probe("broken", n)

        print(f"Bytes={n * 8}, success={success}")

        if success:
            low = mid + 1
        else:
            boundary = n
            high = mid - 1

    if boundary is not None:
        lo, hi = boundary // 2, boundary

        while lo + 1 < hi:
            mid = (lo + hi) // 2

            if probe("broken", mid):
                lo = mid
            else:
                hi = mid

        print(f"Observed timeout boundary: {hi * 8} bytes")
        n = hi
    else:
        print("No deadlock observed in tested range")
        n = 2 ** 20

    assert probe("fixed", n)
    print("Sendrecv verification: PASSED")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        main()