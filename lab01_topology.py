
"""
Lab 1.1: MPI Process Topology and CPU Affinity.

MPI processes are launched by the MPI runtime.
CPU affinity availability depends on the operating system.
"""

import os
import psutil
from common import *

require_size(6)
print_identity()

def get_affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        try:
            return psutil.Process().cpu_affinity()
        except (AttributeError, NotImplementedError, OSError):
            return "Unavailable on macOS"

metadata = (
    rank,
    os.getpid(),
    os.getppid(),
    MPI.Get_processor_name(),
    get_affinity()
)

results = comm.gather(metadata, root=0)

if rank == 0:
    print("\nMPI PROCESS TOPOLOGY")
    print("-" * 85)

    print(
        f"{'Rank':<8}{'PID':<10}{'PPID':<10}"
        f"{'Processor':<30}Affinity"
    )

    for r, pid, ppid, processor, affinity in sorted(results):
        print(
            f"{r:<8}{pid:<10}{ppid:<10}"
            f"{processor:<30}{affinity}"
        )

    assert len(results) == 6
    assert len({item[1] for item in results}) == 6

    print("\nTopology verification: PASSED")
