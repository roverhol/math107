"""
capstone_starter.py -- Plan A vs Plan B on your clip.

Before running: run capstone_preprocess.py so that frames.npy exists in this folder.

YOUR JOB: fill in the four places marked  TODO 1, 2, 3, 4.  Everything else is provided.
Search for "TODO" to find them.  The program stops with a message until all four are done.

Run:  python capstone_starter.py

It creates:
  results.csv            one row per k (errors, storage, times)
  error_vs_k.png         the figure for your one-page document
  singular_values.png    singular values of a frame vs a difference
  planA_k8.gif, planB_k8.gif    playable reconstructions (k = GIF_K)
"""

import csv
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

KS = [1, 2, 4, 8, 16]    # ranks to try (the SAME k is used for every matrix in a plan)
GIF_K = 8                # rank used for the playable GIFs (must be one of KS)
FPS = 15

frames = np.load("frames.npy")       # shape (T, m, n), values between 0 and 1
T, m, n = frames.shape
print(f"{T} frames, each {m} x {n}")


# ------------------------------------------------------------------ TODO 1
def rank_k(A, k):
    """Best rank-k approximation of the matrix A, built from its SVD."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)    # A = U @ diag(s) @ Vt
    # TODO 1: keep only the first k columns of U, the first k singular values s,
    #         and the first k rows of Vt, then multiply them back together.
    raise NotImplementedError("TODO 1: finish rank_k")


# ------------------------------------------------------------------ TODO 2
def rel_err(A, Ahat):
    """Relative Frobenius error  ||A - Ahat||_F / ||A||_F."""
    # TODO 2: use np.linalg.norm(X, 'fro') for the numerator and the denominator.
    raise NotImplementedError("TODO 2: finish rel_err")


# ------------------------------------------------------------------ TODO 3
def storage_rank_k(k, m, n):
    """How many numbers a rank-k factorization stores (U_k, the k singular values, V_k)."""
    # TODO 3: U_k is m-by-k, V_k is n-by-k, and there are k singular values.
    raise NotImplementedError("TODO 3: finish storage_rank_k")


# ------------------------------------------------------------------ Plan A (provided)
def plan_a(frames, k):
    """Compress every frame on its own. Returns (rebuilt frames, seconds)."""
    t0 = time.perf_counter()
    recon = [rank_k(frames[t], k) for t in range(T)]
    return recon, time.perf_counter() - t0


# ------------------------------------------------------------------ TODO 4
def plan_b(frames, k):
    """Compress frame 1, then each difference D_t = F_t - F_(t-1). Returns (rebuilt frames, seconds)."""
    t0 = time.perf_counter()
    recon = [rank_k(frames[0], k)]               # rebuilt frame 1
    for t in range(1, T):
        D = frames[t] - frames[t - 1]            # the true difference
        # TODO 4: rebuilt frame t  =  rebuilt frame (t-1)  +  rank-k version of D.
        #         Append it to recon.  (recon[-1] is rebuilt frame t-1.)
        raise NotImplementedError("TODO 4: finish plan_b")
    return recon, time.perf_counter() - t0


# ================================================================== Everything below is provided
def frame_errors(recon):
    return [rel_err(frames[t], recon[t]) for t in range(T)]


def save_gif(recon, path):
    imgs = [Image.fromarray((255 * np.clip(G, 0, 1)).astype(np.uint8)) for G in recon]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / FPS), loop=0)


rows = []
for k in KS:
    recon_a, time_a = plan_a(frames, k)
    recon_b, time_b = plan_b(frames, k)
    err_a, err_b = frame_errors(recon_a), frame_errors(recon_b)
    rows.append({
        "k": k,
        "A_mean_err": np.mean(err_a), "A_worst_err": np.max(err_a),
        "B_mean_err": np.mean(err_b), "B_worst_err": np.max(err_b),
        "A_storage": T * storage_rank_k(k, m, n),
        "B_storage": T * storage_rank_k(k, m, n),
        "full_storage": T * m * n,
        "A_seconds": time_a, "B_seconds": time_b,
    })
    if k == GIF_K:
        save_gif(recon_a, f"planA_k{k}.gif")
        save_gif(recon_b, f"planB_k{k}.gif")

print()
print("  k   A mean err   B mean err   B worst err   storage (A = B)   full    A sec   B sec")
for r in rows:
    print(f"{r['k']:>3}   {r['A_mean_err']:10.4f}   {r['B_mean_err']:10.4f}   "
          f"{r['B_worst_err']:11.4f}   {r['A_storage']:15d}   {r['full_storage']:5d}   "
          f"{r['A_seconds']:6.3f}  {r['B_seconds']:6.3f}")

with open("results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# Figure 1: mean relative error vs k for both plans
plt.figure(figsize=(5, 3.5))
plt.plot(KS, [r["A_mean_err"] for r in rows], "o-", label="Plan A (each frame)")
plt.plot(KS, [r["B_mean_err"] for r in rows], "s-", label="Plan B (frame + differences)")
plt.xlabel("rank k")
plt.ylabel("mean relative error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("error_vs_k.png", dpi=150)

# Figure 2: singular values of a middle frame vs the difference leading into it
mid = T // 2
s_frame = np.linalg.svd(frames[mid], compute_uv=False)
s_diff = np.linalg.svd(frames[mid] - frames[mid - 1], compute_uv=False)
nsv = min(40, len(s_frame))
idx = np.arange(1, nsv + 1)
plt.figure(figsize=(5, 3.5))
plt.semilogy(idx, s_frame[:nsv], "o-", label=f"frame F_{mid + 1}")
plt.semilogy(idx, s_diff[:nsv], "s-", label=f"difference D_{mid + 1}")
plt.xlabel("index i")
plt.ylabel("singular value sigma_i")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("singular_values.png", dpi=150)

print("\nSaved results.csv, error_vs_k.png, singular_values.png, and the GIFs.")
