# Persian BPE Tokenizer

I implemented byte-level BPE merge counting, training and encoding, incremental UTF-8 decoding and three policies for the Persian zero-width non-joiner (ZWNJ). The tokenizer represents unseen Unicode characters as bytes.

| ZWNJ policy | Input after preprocessing |
| --- | --- |
| Keep | می‌روم |
| Space | می روم |
| Remove | میروم |

In the saved course experiment, the mean number of tokens per Persian word was 10.55 at a 256-entry vocabulary budget, 3.65 at 400 and 2.34 at 1,000. These counts describe the course test set and mix of training text.

![Mean tokens per word by vocabulary budget](vocabulary-budget.png)

[Implementation](tokenizer.py) · [Notebook](persian-bpe.ipynb)

Run `python3 demo.py` from this folder. The demo uses four bundled sentences and checks that batch and streaming decoding recover the preprocessed text. The chart summarizes the original experiment.

Adapted from the course tokenization practical.
