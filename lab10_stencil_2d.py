import numpy as np
from common import *

require_size(6, 9)
print_identity()

dims = MPI.Compute_dims(size, [0, 0])

cart = comm.Create_cart(
    dims,
    periods=[True, True],
    reorder=True
)

cart_rank = cart.Get_rank()
coords = cart.Get_coords(cart_rank)

north, south = cart.Shift(0, 1)
west, east = cart.Shift(1, 1)

print(
    f"World rank={rank}, cart rank={cart_rank}, "
    f"coords={coords}, "
    f"N={cart.Get_coords(north)}, "
    f"S={cart.Get_coords(south)}, "
    f"W={cart.Get_coords(west)}, "
    f"E={cart.Get_coords(east)}"
)

u = np.zeros((66, 66), dtype=np.float64)
u[1:-1, 1:-1] = (S % 50) + rank * 3.14


def mass():
    local_mass = np.sum(u[1:-1, 1:-1])

    return comm.allreduce(
        local_mass,
        op=MPI.SUM
    )


def exchange(send, destination, source, tag):
    sendbuf = np.ascontiguousarray(send)
    recvbuf = np.empty_like(sendbuf)

    cart.Sendrecv(
        sendbuf,
        dest=destination,
        sendtag=tag,
        recvbuf=recvbuf,
        source=source,
        recvtag=tag
    )

    return recvbuf


initial_mass = mass()

if rank == 0:
    print("Cartesian dimensions:", dims)
    print(f"Step 0: mass={initial_mass:.12f}")

for step in range(1, 251):
    u[0, 1:-1] = exchange(
        u[-2, 1:-1], south, north, 10
    )

    u[-1, 1:-1] = exchange(
        u[1, 1:-1], north, south, 11
    )

    u[1:-1, 0] = exchange(
        u[1:-1, -2], east, west, 12
    )

    u[1:-1, -1] = exchange(
        u[1:-1, 1], west, east, 13
    )

    updated = (
        u[1:-1, 1:-1]
        + u[:-2, 1:-1]
        + u[2:, 1:-1]
        + u[1:-1, :-2]
        + u[1:-1, 2:]
    ) / 5.0

    u[1:-1, 1:-1] = updated

    if step in (125, 250):
        current_mass = mass()
        drift = abs(current_mass - initial_mass)

        if rank == 0:
            print(
                f"Step {step}: mass={current_mass:.12f}, "
                f"drift={drift:.12e}"
            )

        assert drift < 1e-9, f"Mass drift: {drift}"

cart.Free()

if rank == 0:
    print("Mass conservation: PASSED")