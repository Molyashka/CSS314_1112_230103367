import numpy as np
from common import *

require_size(8)
print_identity()

color = rank % 2

sub = comm.Split(color=color, key=rank)

shm = comm.Split_type(
    MPI.COMM_TYPE_SHARED,
    key=rank
)

sub_rank = sub.Get_rank()
shm_rank = shm.Get_rank()

rng = np.random.default_rng(S + rank)
local = rng.random(500)

prefix = np.zeros_like(local)

sub.Exscan(
    local,
    prefix,
    op=MPI.SUM
)

if sub_rank == 0:
    prefix.fill(0)

group_total = np.zeros_like(local)

sub.Reduce(
    local,
    group_total,
    op=MPI.SUM,
    root=0
)

remote_leader = 1 if color == 0 else 0

inter = sub.Create_intercomm(
    0,
    comm,
    remote_leader,
    99
)

checksum = None

if sub_rank == 0:
    remote_total = np.empty_like(group_total)

    inter.Sendrecv(
        group_total,
        dest=0,
        sendtag=20,
        recvbuf=remote_total,
        source=0,
        recvtag=20
    )

    combined = group_total + remote_total
    checksum = float(np.sum(combined))

checksum = sub.bcast(checksum, root=0)

expected_checksum = comm.allreduce(
    float(np.sum(local)),
    op=MPI.SUM
)

assert np.isclose(checksum, expected_checksum)

group_vectors = sub.allgather(local)

expected_prefix = np.zeros_like(local)

for r in range(sub_rank):
    expected_prefix += group_vectors[r]

assert np.allclose(prefix, expected_prefix)

mapping = comm.gather(
    (
        rank,
        color,
        sub_rank,
        shm_rank,
        checksum
    ),
    root=0
)

if rank == 0:
    print("\nRANK MAPPING")

    print(
        f"{'World':<8}{'Color':<8}"
        f"{'Sub':<8}{'Shared':<8}Checksum"
    )

    for world, c, sr, shr, check in sorted(mapping):
        print(
            f"{world:<8}{c:<8}"
            f"{sr:<8}{shr:<8}{check:.10f}"
        )

    print("Hierarchical aggregation: PASSED")

inter.Free()
sub.Free()
shm.Free()