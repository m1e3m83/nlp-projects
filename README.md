# NLP Projects

Selected practical work by Mohamad Esmaeili Marandi from a natural language processing course. Each project links to implementation code and explains the experiments and their limitations.

## Featured projects

| Project | Implementation and result |
| --- | --- |
| [LLM Data Curation and Scaling](projects/llm-data-and-scaling/) | MinHash/LSH deduplication, perplexity filtering, corpus mixing, scaling-law fits and grouped-query attention. The course run went from 2,421 documents after exact deduplication to 2,314 after near-deduplication. |
| [Persian BPE Tokenizer](projects/persian-bpe-tokenizer/) | Byte-level BPE with streaming UTF-8 decoding and three zero-width non-joiner policies. In the course run, Persian token count fell from 10.55 to 3.65 tokens per word between vocabulary budgets of 256 and 400. |

## Other practicals

- [Causal vs. Masked Language Modeling](practicals/causal-vs-masked-lm/) tests how access to right-hand context affects missing-word prediction.
- [Transformer Translation](practicals/transformer-translation/) implements masked attention and examines generalization on a synthetic language.
- [Skip-Gram Word Embeddings](practicals/skipgram-word-embeddings/) implements negative-sampling loss and explores nearest neighbors and word analogies.

The featured projects include runnable examples. The practical notebooks demonstrate selected implementations using small inputs. Results cited from coursework come from the saved runs. The course corpora, assignment handouts and training artifacts are held in the course archive.
