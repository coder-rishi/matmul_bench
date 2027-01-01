from matmul import *
from time import perf_counter as pc
from collections import defaultdict
import numpy as np

funcs = {
	"ijk": matmul_ijk,
	"ikj": matmul_ikj,
	"jik": matmul_jik,
	"jki": matmul_jki,
	"kij": matmul_kij,
	"kji": matmul_kji,
	"np": np.matmul
	}


def run_times(shape1: tuple[int, int], shape2: tuple[int, int], n=500, N=100, ty="randint"):
	if shape1==None and shape2==None:
		shape1, shape2 = (10, 1), (1, 10)
	times = defaultdict(list[float])
	for func in funcs:
		for _ in range(N):
			times[func].append(matmul_time(funcs[func], ty, shape1, shape2, n=n))

	return times


if __name__ == "__main__":
	shape1, shape2 = (10, 10), (10, 10)
	n=500
	N=100
	times = run_times(shape1, shape2, n, N, "randfloat")
	print("MEAN TIMES:")
	sorted_times = dict(sorted(times.items(), key=lambda t: sum(t[1])))
	for func in sorted_times:
		print(f"{func}: {sum(times[func]) * 1e6 / N} microseconds")
