import numpy as np

from analysis import (
    exact_groups, fit_power_law, gqa_attention, kv_cache_bytes, lsh_candidates,
    minhash_signature, mix_sampler, mix_weights, perplexity, ppl_filter,
    predict, shingles,
)

base = "the tokenizer reads bytes and learns frequent pairs in a corpus"
texts = [base, base, base + " sample", "an unrelated document"]
print("Exact duplicate groups:", exact_groups(texts))
signatures = [minhash_signature(shingles(text)) for text in texts]
print("Near-duplicate candidates:", sorted(lsh_candidates(signatures)))

rows = [{"text": text} for text in texts]
ppls = [perplexity([-1.0, -1.5]), None, perplexity([-2.0]), 30.0]
retained = ppl_filter(rows, ppls, threshold=10)
assert retained == [rows[0], rows[2]]
tiers = [[row] for row in retained]
sizes = [len(tier[0]["text"].split()) for tier in tiers]
weights = mix_weights(sizes, alpha=0.5)
print("Tier probabilities:", weights.round(3))
samples = mix_sampler(tiers, weights, 40, np.random.default_rng(0))
assert sum(len(row["text"].split()) for _, row in samples) >= 40

sizes = np.geomspace(1e5, 1e7, 8)
losses = 3 + 5 * sizes ** -0.15
params = fit_power_law(sizes, losses)
assert np.allclose(predict(params, sizes), losses, atol=0.01)
print("Fitted exponent on synthetic losses:", round(params[1], 3))

rng = np.random.default_rng(0)
q = rng.normal(size=(8, 4, 16))
k, v = rng.normal(size=(2, 4, 16)), rng.normal(size=(2, 4, 16))
gqa = gqa_attention(q, k, v)
mha = gqa_attention(q, k.repeat(4, axis=0), v.repeat(4, axis=0))
assert np.allclose(gqa, mha)
print("GQA/MHA cache-size ratio:",
      kv_cache_bytes(4, 2, 16, 128) / kv_cache_bytes(4, 8, 16, 128))
