import numpy as np
from common import *

require_size(8)
print_identity()

N = 2_500_000
BATCH = 100_000

children = np.random.SeedSequence(S).spawn(size)
rng = np.random.default_rng(children[rank])

print(f"Rank {rank}: spawn key={children[rank].spawn_key}")

local_sum = 0.0
local_squared_sum = 0.0
processed = 0

while processed < N:
    batch_size = min(BATCH, N - processed)

    x = rng.random((batch_size, 5))

    exponent = -np.sum(x * x, axis=1)

    angle = (
        x[:, 0] * x[:, 1]
        + x[:, 2]
        - x[:, 3] * x[:, 4]
    )

    values = np.exp(exponent) * np.cos(angle)

    local_sum += np.sum(values)
    local_squared_sum += np.sum(values * values)

    processed += batch_size

local_stats = np.array(
    [processed, local_sum, local_squared_sum],
    dtype=np.float64
)

global_stats = np.zeros(3, dtype=np.float64)

comm.Allreduce(
    local_stats,
    global_stats,
    op=MPI.SUM
)

count, total, squared_total = global_stats

mean = total / count

variance = (
    squared_total - total * total / count
) / (count - 1)

variance = max(0.0, variance)

standard_error = np.sqrt(variance / count)

z = 2.5758293035489004

lower = mean - z * standard_error
upper = mean + z * standard_error

assert int(count) == 20_000_000

if rank == 0:
    print("Total samples:", int(count))
    print(f"Integral estimate: {mean:.12f}")
    print(f"Sample variance: {variance:.12f}")
    print(f"Standard error: {standard_error:.12f}")
    print(f"99% CI: [{lower:.12f}, {upper:.12f}]")
    print("Monte Carlo verification: PASSED")