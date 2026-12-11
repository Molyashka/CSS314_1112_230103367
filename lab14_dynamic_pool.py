import math
import time
from common import *

require_size(6)
print_identity()

TAG_WORK = 1
TAG_STOP = 2
TAG_RESULT = 3

TASK_COUNT = 64


def smallest_factor(n):
    if n % 2 == 0:
        return 2

    limit = math.isqrt(n)

    for divisor in range(3, limit + 1, 2):
        if n % divisor == 0:
            return divisor

    return n


def solve_task(task):
    task_id, number = task

    start = time.process_time()

    factor = smallest_factor(number)

    elapsed = time.process_time() - start

    return (
        task_id,
        number,
        factor,
        elapsed
    )


comm.Barrier()
parallel_start = MPI.Wtime()

if rank == 0:
    tasks = [
        (
            t,
            10**12 + (S % 10**6) + t * 9973
        )
        for t in range(TASK_COUNT)
    ]

    next_task = 0
    completed = 0
    results = {}

    statistics = {
        worker: [0, 0.0]
        for worker in range(1, size)
    }

    for worker in range(1, size):
        comm.send(
            tasks[next_task],
            dest=worker,
            tag=TAG_WORK
        )

        next_task += 1

    while completed < TASK_COUNT:
        status = MPI.Status()

        comm.probe(
            source=MPI.ANY_SOURCE,
            tag=TAG_RESULT,
            status=status
        )

        worker = status.Get_source()

        task_id, number, factor, elapsed = comm.recv(
            source=worker,
            tag=TAG_RESULT
        )

        results[task_id] = (number, factor)

        statistics[worker][0] += 1
        statistics[worker][1] += elapsed

        completed += 1

        if next_task < TASK_COUNT:
            comm.send(
                tasks[next_task],
                dest=worker,
                tag=TAG_WORK
            )

            next_task += 1

    for worker in range(1, size):
        comm.send(
            None,
            dest=worker,
            tag=TAG_STOP
        )

else:
    while True:
        status = MPI.Status()

        task = comm.recv(
            source=0,
            tag=MPI.ANY_TAG,
            status=status
        )

        if status.Get_tag() == TAG_STOP:
            break

        result = solve_task(task)

        comm.send(
            result,
            dest=0,
            tag=TAG_RESULT
        )

comm.Barrier()

parallel_time = MPI.Wtime() - parallel_start

if rank == 0:
    serial_start = MPI.Wtime()

    serial_results = {}

    for task in tasks:
        task_id, number, factor, _ = solve_task(task)

        serial_results[task_id] = (
            number,
            factor
        )

    serial_time = MPI.Wtime() - serial_start

    assert results == serial_results
    assert len(results) == TASK_COUNT

    print("\nLOAD BALANCE SUMMARY")

    print(
        f"{'Worker':<10}{'Tasks':<10}"
        f"{'CPU time (s)':<20}Utilization"
    )

    for worker, (count, busy) in statistics.items():
        utilization = 100 * busy / parallel_time

        print(
            f"{worker:<10}{count:<10}"
            f"{busy:<20.6f}{utilization:.2f}%"
        )

    print(f"Parallel time: {parallel_time:.6f} s")
    print(f"Serial time: {serial_time:.6f} s")
    print(f"Speedup: {serial_time / parallel_time:.4f}x")
    print("Completed tasks:", len(results))
    print("Dynamic task pool: PASSED")