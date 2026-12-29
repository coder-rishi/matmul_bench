# Matrix multiplication done in six possible orders (all permutations of ijk)

def matmul_ijk(a: list[list], b: list[list]) -> list[list]:
    m1, n1 = len(a), len(a[0])
    m2, n2 = len(b), len(b[0])
    assert n1 == m2
    c = [[0 for n in range(n2)] for m in range(m1)]
    for i in range(m1):
        for j in range(n2):
            cij = 0
            for k in range(n1):
                cij += a[i][k] * b[k][j]
            c[i][j] = cij

    return c


def matmul_jik(a: list[list], b: list[list]) -> list[list]:
    m1, n1 = len(a), len(a[0])
    m2, n2 = len(b), len(b[0])
    assert n1 == m2
    c = [[0 for n in range(n2)] for m in range(m1)]
    for j in range(n2):
        for i in range(m1):
            cij = 0
            for k in range(n1):
                cij += a[i][k] * b[k][j]
            c[i][j] = cij

    return c

def matmul_ikj(a: list[list], b: list[list]) -> list[list]:
    m1, n1 = len(a), len(a[0])
    m2, n2 = len(b), len(b[0])
    assert n1 == m2
    c = [[0 for n in range(n2)] for m in range(m1)]
    for i in range(m1):
        for k in range(n1):
            for j in range(n2):
                c[i][j] += a[i][k] * b[k][j]

    return c

def matmul_kij(a: list[list], b: list[list]) -> list[list]:
    m1, n1 = len(a), len(a[0])
    m2, n2 = len(b), len(b[0])
    assert n1 == m2
    c = [[0 for n in range(n2)] for m in range(m1)]
    for k in range(n1):
        for i in range(m1):
            for j in range(n2):
                c[i][j] += a[i][k] * b[k][j]

    return c

def matmul_jki(a: list[list], b: list[list]) -> list[list]:
    m1, n1 = len(a), len(a[0])
    m2, n2 = len(b), len(b[0])
    assert n1 == m2
    c = [[0 for n in range(n2)] for m in range(m1)]
    for j in range(n2):
        for k in range(n1):
            for i in range(m1):
                c[i][j] += a[i][k] * b[k][j]

    return c

def matmul_kji(a: list[list], b: list[list]) -> list[list]:
    m1, n1 = len(a), len(a[0])
    m2, n2 = len(b), len(b[0])
    assert n1 == m2
    c = [[0 for n in range(n2)] for m in range(m1)]
    for k in range(n1):
        for j in range(n2):
            for i in range(m1):
                c[i][j] += a[i][k] * b[k][j]

    return c



# timing function - on randomized input matrices
def matmul_time(f, ty: str, s1: tuple[int, int], s2: tuple[int, int], n: int = 100, warmup=True):
    import time
    import random
    assert s1[1] == s2[0]
    assert s1[0] > 0 and s1[1] > 0 and s2[0] > 0 and s2[1] > 0
    if ty == "randint":
        total = 0
        for _ in range(n + 100):
            a = [[random.randint(0, 9) for _ in range(s1[1])] for _ in range(s1[0])]
            b = [[random.randint(0, 9) for _ in range(s2[1])] for _ in range(s2[0])]
            start = time.perf_counter()
            result = f(a, b)
            end = time.perf_counter()
            total += ((end - start) if _ >= 100 else 0) if warmup else end-start
        return total / n
    elif ty == "randfloat":
        total = 0
        for _ in range(n):
            a = [[random.random() for _ in range(s1[1])] for _ in range(s1[0])]
            b = [[random.random() for _ in range(s2[1])] for _ in range(s2[0])]
            start = time.perf_counter()
            result = f(a, b)
            end = time.perf_counter()
            total += ((end - start) if _ >= 100 else 0) if warmup else end-start
        return total / n
    else:
        raise ValueError("ty must be one of ['randint', 'randfloat']")


if __name__ == "__main__":
    import numpy as np

    a1 = [[1, 3], [0, 1]]
    b1 = [[2, 0], [0, 2]]

    N = 1000
    shape1, shape2 = (10, 1), (1, 10)

    print(np.matmul(a1, b1))
    print("np.matmul:", matmul_time(np.matmul, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")
    print("ijk      :", matmul_time(matmul_ijk, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")
    print("ikj      :", matmul_time(matmul_ikj, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")
    print("jik      :", matmul_time(matmul_jik, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")
    print("jki      :", matmul_time(matmul_jki, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")
    print("kji      :", matmul_time(matmul_kji, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")
    print("kij      :", matmul_time(matmul_kij, "randfloat", shape1, shape2, n=N) * 1000000, "microseconds")