from common import *

require_size(5)
print_identity()

violations = 0
total_trials = 20

for trial in range(total_trials):
    comm.Barrier()

    if rank == 0:
        results = {}
        arrivals = []

        for step in range(8):
            status = MPI.Status()

            value = comm.recv(
                source=MPI.ANY_SOURCE,
                tag=MPI.ANY_TAG,
                status=status
            )

            worker = status.Get_source()
            phase = status.Get_tag()

            results[(worker, step)] = value
            arrivals.append((worker, phase))

        phase1_seen = set()
        corrupted = False

        for worker, phase in arrivals:
            if phase == 1:
                phase1_seen.add(worker)
            elif len(phase1_seen) < size - 1:
                corrupted = True

        violations += int(corrupted)

        print(
            f"Trial {trial + 1}: "
            f"{arrivals}, violation={corrupted}"
        )

    else:
        for phase in (1, 2):
            payload = S + rank * 100 + phase
            comm.send(payload, dest=0, tag=phase)

    comm.Barrier()

if rank == 0:
    print(f"Out-of-order trials: {violations}/{total_trials}")
    print(f"Frequency: {100 * violations / total_trials:.2f}%")

corrected = {}

for phase in (1, 2):
    if rank == 0:
        for _ in range(size - 1):
            status = MPI.Status()

            comm.probe(
                source=MPI.ANY_SOURCE,
                tag=phase,
                status=status
            )

            worker = status.Get_source()

            value = comm.recv(
                source=worker,
                tag=phase
            )

            corrected[(worker, phase)] = value
    else:
        comm.send(
            S + rank * 100 + phase,
            dest=0,
            tag=phase
        )

    comm.Barrier()

if rank == 0:
    expected = {
        (worker, phase): S + worker * 100 + phase
        for worker in range(1, size)
        for phase in (1, 2)
    }

    assert corrected == expected

    print("Corrected results:", corrected)
    print("Phase reconstruction: PASSED")