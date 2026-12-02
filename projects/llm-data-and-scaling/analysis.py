import math
import zlib

import numpy as np

P = 2**31 - 1
hash_rng = np.random.default_rng(42)
A = hash_rng.integers(1, P, size=64)
B = hash_rng.integers(0, P, size=64)


def h32(text):
    return zlib.crc32(text.encode("utf-8"))


def tok_count(text):
    return len(text.split())


def exact_groups(texts):
    """Group identical texts; return groups (index lists, ascending) with len>=2,
    ordered by each group's first index."""
    by_text = {}
    for i, t in enumerate(texts):
        by_text.setdefault(t, []).append(i)
    groups = [g for g in by_text.values() if len(g) >= 2]
    groups.sort(key=lambda g: g[0])
    return groups


def shingles(text, k=5):
    """Word k-grams joined by a space. Fewer than k words → one shingle: the whole text."""
    words = text.split()
    if len(words) < k:
        return {text}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash_signature(sh):
    """64 values: min over s in sh of (A[i] * (h32(s) % P) + B[i]) % P."""
    if not sh:
        # Defensive: shingles() never returns an empty set, but stay safe.
        return np.full(64, P, dtype=np.int64)
    # Precompute h32(s) % P once per shingle
    vals = np.fromiter((h32(s) % P for s in sh), dtype=np.int64, count=len(sh))
    # (64, |sh|) matrix of (A[i] * v + B[i]) % P, then min along shingle axis.
    # Max |A[i]|*|v| < P*P = (2**31-1)^2 < 2**62 → no int64 overflow.
    hashed = (A[:, None] * vals[None, :] + B[:, None]) % P
    return hashed.min(axis=1)


def lsh_candidates(sigs, bands=16, rows=4):
    """All pairs (i, j) with i < j whose signatures match exactly in ≥1 band."""
    sigs = np.asarray(sigs)
    if sigs.size == 0 and len(sigs) == 0:
        return set()
    n, dim = sigs.shape
    assert dim == bands * rows, f"signature length {dim} != bands*rows {bands * rows}"
    candidates = set()
    for b in range(bands):
        block = sigs[:, b * rows:(b + 1) * rows]          # (n, rows)
        buckets = {}
        for i in range(n):
            key = block[i].tobytes()                       # fast, exact band key
            buckets.setdefault(key, []).append(i)
        for idxs in buckets.values():
            m = len(idxs)
            if m < 2:
                continue
            for a in range(m):
                ia = idxs[a]
                for c in range(a + 1, m):
                    candidates.add((ia, idxs[c]))          # ia < idxs[c] since idxs is ascending
    return candidates


def perplexity(logprobs):
    return math.exp(-np.mean(logprobs))

def ppl_filter(rows, ppls, threshold=None, quantile=None):
    """Keep the rows with perplexity <= threshold. If quantile is given, the threshold is that quantile of the
    non-missing perplexities. Drop rows whose perplexity is None and keep the original order."""
    if quantile is not None:
        observed = [ppl for ppl in ppls if ppl is not None]
        if not observed:
            return []
        threshold = np.quantile(observed, quantile)
    if threshold is None:
        threshold = math.inf
    return [row for row, ppl in zip(rows, ppls)
            if ppl is not None and ppl <= threshold]


def mix_weights(sizes, alpha):
    """Return probabilities proportional to size ** alpha."""
    scores = np.asarray(sizes, dtype=float) ** alpha
    total = scores.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Tier sizes and alpha must yield finite, positive total weight.")
    return scores / total

def mix_sampler(tiers, weights, budget, rng):
    """Draw (tier_index, doc) pairs with rng until the total tok_count reaches budget."""
    samples = []
    if budget <= 0:
        return samples

    probabilities = np.asarray(weights, dtype=float) * [bool(len(tier)) for tier in tiers]
    total = probabilities.sum()
    if total <= 0 or not any(
        tok_count(doc["text"]) > 0
        for tier, weight in zip(tiers, probabilities) if weight > 0
        for doc in tier
    ):
        raise ValueError("A positive budget requires tokens in a tier with positive weight.")
    probabilities /= total

    tokens = 0
    while tokens < budget:
        tier_index = int(rng.choice(len(tiers), p=probabilities))
        tier = tiers[tier_index]
        doc = tier[rng.integers(len(tier))]
        samples.append((tier_index, doc))
        tokens += tok_count(doc["text"])
    return samples


def fit_power_law(N, L):
    N = np.asarray(N, dtype=float)
    L = np.asarray(L, dtype=float)

    best_params = None
    best_sse = np.inf

    for c in np.linspace(0, 0.999 * L.min(), 300):
        y = np.log(L - c)
        x = np.log(N)

        slope, intercept = np.polyfit(x, y, 1)

        alpha = -slope
        a = np.exp(intercept)

        pred = a * N ** (-alpha) + c
        sse = np.sum((pred - L) ** 2)

        if sse < best_sse:
            best_sse = sse
            best_params = (a, alpha, c)

    return best_params

def predict(params, N):
    a, alpha, c = params
    return a * np.asarray(N, float) ** (-alpha) + c

def flops(N, D):
    return 6 * N * D

def best_under_budget(df, budget, tol=0.1):
    compute = flops(df["N"].to_numpy(dtype=float),
                    df["D"].to_numpy(dtype=float))

    mask = np.abs(compute - budget) <= tol * budget
    candidates = df[mask]

    if candidates.empty:
        raise ValueError(f"No runs found within {tol:.0%} of budget {budget}")

    return candidates.loc[candidates["loss"].idxmin()]

def frontier_slope(df, budgets, tol=0.1):
    n_opt = [best_under_budget(df, b, tol)["N"] for b in budgets]
    return np.polyfit(np.log10(budgets), np.log10(n_opt), 1)[0]


def gqa_attention(q, k, v):
    """q: (n_q, T, hd); k and v: (n_kv, T, hd). Return (n_q, T, hd). Causal attention with scores divided by
    sqrt(hd). Query head i uses kv head i // g, where g = n_q // n_kv. numpy only."""
    n_q, seq_len, head_dim = q.shape
    n_kv = k.shape[0]
    if n_kv == 0 or n_q % n_kv:
        raise ValueError("The number of K/V heads must evenly divide the query heads.")
    if seq_len == 0:
        return q.copy()

    # Group consecutive query heads so each group can share its K/V head.
    grouped_q = q.reshape(n_kv, n_q // n_kv, seq_len, head_dim)
    scores = (grouped_q @ k[:, None].swapaxes(-1, -2)) / np.sqrt(head_dim)
    future = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    scores = np.where(future, -np.inf, scores)

    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return (weights @ v[:, None]).reshape(q.shape)

def kv_cache_bytes(n_layers, n_kv, head_dim, seq_len, batch=1, bytes_per=2):
    """Bytes needed for the keys and values of all layers, all positions and the whole batch."""
    return 2 * n_layers * n_kv * head_dim * seq_len * batch * bytes_per


def paired_bootstrap_ci(a, b, n_boot=2000, level=0.95, rng=None):
    """Bootstrap interval (lower, upper) of mean(a - b). Resample the same document indices for a and b.
    rng=None means np.random.default_rng(0)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("Provide non-empty, paired one-dimensional loss arrays.")
    if n_boot <= 0 or not 0 < level < 1:
        raise ValueError("Use a positive number of resamples and a level between 0 and 1.")
    if rng is None:
        rng = np.random.default_rng(0)

    differences = a - b
    means = np.empty(n_boot)
    for i in range(n_boot):
        indices = rng.integers(differences.size, size=differences.size)
        means[i] = differences[indices].mean()

    tail = (1 - level) / 2
    lower, upper = np.quantile(means, [tail, 1 - tail])
    return float(lower), float(upper)
