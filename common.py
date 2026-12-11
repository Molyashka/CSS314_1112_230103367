
import os
import socket
import getpass
import hashlib
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

username = getpass.getuser()
hostname = socket.gethostname()

S = int(
    hashlib.sha256(
        f"{username}@{hostname}".encode()
    ).hexdigest()[:8],
    16
)

def print_identity():
    info = comm.gather(
        (rank, os.getpid(), username, hostname, S),
        root=0
    )

    if rank == 0:
        print(f"Username: {username}")
        print(f"Hostname: {hostname}")
        print(f"Seed: {S}")
        print(f"MPI processes: {size}")

        for r, pid, user, host, seed in info:
            print(f"Rank {r}: PID={pid}")

    comm.Barrier()

def require_size(*allowed):
    if size not in allowed:
        if rank == 0:
            print(f"Required process counts: {allowed}")
        raise SystemExit(1)
