import numpy as np
from common import *

require_size(4)
print_identity()

first_exit = 500

for iteration in range(1, 500):
    residual = abs(np.sin(S + rank * iteration))

    if residual < 0.05:
        first_exit = iteration
        break

exit_iterations = comm.gather(first_exit, root=0)

if rank == 0:
    print("Individual exit iterations:", exit_iterations)

    earliest = min(exit_iterations)

    if earliest < 500:
        exiting = [
            r for r, value in enumerate(exit_iterations)
            if value == earliest
        ]

        if len(exiting) < size:
            print("Predicted divergence iteration:", earliest)
            print("Exiting ranks:", exiting)
        else:
            print("All ranks exit together.")
    else:
        print("No early exit detected.")

converged = False
global_max = float("inf")

for iteration in range(1, 500):
    residual = abs(np.sin(S + rank * iteration))

    global_max = comm.allreduce(
        residual,
        op=MPI.MAX
    )

    converged = comm.allreduce(
        bool(residual < 0.05),
        op=MPI.LAND
    )

    if rank == 0:
        print(
            f"Iteration {iteration}: "
            f"global residual={global_max:.10f}"
        )

    if converged:
        break

if rank == 0:
    print("Final iteration:", iteration)
    print("Final residual:", global_max)
    print("Converged:", converged)

comm.Barrier()

if rank == 0:
    print("Collective synchronization: PASSED")