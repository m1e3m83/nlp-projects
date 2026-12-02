from tokenizer import BPETokenizer, apply_zwnj_policy, bpe_decode_stream

examples = ["می‌روم خانه", "می‌رود خانه", "فردا می‌روم", "امروز می‌رود"]
sample = "می‌روم خانه"
for policy in ("keep", "space", "remove"):
    tok = BPETokenizer(vocab_size=280)
    tok.train([apply_zwnj_policy(text, policy) for text in examples])
    text = apply_zwnj_policy(sample, policy)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert "".join(bpe_decode_stream(tok, ids, flush=True)) == text
    print(f"{policy:6}  {text!r:22}  {len(ids)} tokens")
