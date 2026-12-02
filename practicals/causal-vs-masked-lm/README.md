# Causal vs. Masked Language Modeling

I compared next-token prediction and masked-token prediction. On 500 saved story probes, top-1 accuracy was 44.6% for the causal model with a prefix, 64.8% for the masked model with both sides and 25.0% for the masked model with the left side only. These settings expose different amounts of context.

[Open the practical notebook](causal-vs-masked-lm.ipynb). Run it in a Python environment with PyTorch to see the implementation on small example inputs.
