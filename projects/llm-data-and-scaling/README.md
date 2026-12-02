# LLM Data Curation and Scaling

I implemented exact duplicate grouping and MinHash/LSH candidate generation, filtered documents using perplexity, and sampled quality tiers under a token budget. I also fit a power law to model-size versus loss data, analyzed compute-constrained runs, implemented causal grouped-query attention in NumPy, and used a paired bootstrap to estimate uncertainty in loss differences.

| Saved course result | Scope |
| --- | --- |
| 2,421 → 2,314 documents | Near-deduplication after exact deduplication |
| 2,314 → 1,990 documents | Perplexity filter at a threshold of 12,000 |
| 2,048 → 1,024 KV bytes/token | Supplied attention benchmark with 8 versus 4 KV heads. Mean loss changed from 5.2921 to 5.3198. |

![Validation loss versus model size](scaling-fit.png)

The plotted training runs were supplied with the assignment. The curve fits six model sizes at a fixed token count. The fitted exponent of 0.0385 describes this small benchmark.

[Implementation](analysis.py) · [Notebook](llm-data-and-scaling.ipynb)

From this folder, install NumPy and run `python3 demo.py`. The demo uses synthetic inputs and checks that grouped attention agrees with ordinary multi-head attention when the key and value heads are repeated explicitly.

Adapted from the course web-text and scaling-laws practical.
