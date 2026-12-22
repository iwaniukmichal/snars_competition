import os
import time
import numpy as np


def mcl(A: np.ndarray, p: int = 2, alpha: float = 2.0, max_iter: int = 1000):
    """
    Markov Clustering (MCL).

    Args:
    - A: adjacency matrix
    - p: expansion power
    - alpha: inflation param
    """
    M = A.astype(np.float32).copy()
    M /= M.sum(axis=0, keepdims=True)

    for _ in range(max_iter):
        M_prev = M.copy()

        # expansion
        M = np.linalg.matrix_power(M, p)

        # inflation
        M = np.power(M, alpha)
        M /= M.sum(axis=0, keepdims=True)

        if np.max(np.abs(M - M_prev)) < 1e-8:
            break

    M[M < 1e-8] = 0.0
    communities = [set(np.where(row > 0)[0]) for row in M if row.any()]
    return communities


if __name__ == "__main__":
    files = ["D1-UNC.csv", "D2-UNC.csv", "D3-UNC.csv"]
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    for path in files:
        A = np.loadtxt(path, delimiter=",", dtype=np.float32)

        start = time.perf_counter()
        communities = mcl(A)
        elapsed = time.perf_counter() - start

        labels = {}
        for cid, community in enumerate(communities, start=1):
            for node in community:
                labels[node] = cid

        with open(os.path.join(out_dir, path), "w") as f:
            for node in range(len(A)):
                f.write(f"{node + 1},{labels[node]}\n")

        print(f"{path}, {elapsed:.6f}")
