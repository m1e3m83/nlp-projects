import codecs
import re
from collections import Counter

Z = "\u200c"


class BPETokenizer:
    """Byte-level BPE. Starts from the 256 byte values and learns merges on top."""

    def __init__(self, vocab_size=400):
        self.vocab_size_target = vocab_size
        self.merges = []  # ordered by learning time (= priority)
        self.ranks = {}  # pair -> rank (lower = applied first)
        self.b2i = {bytes([i]): i for i in range(256)}  # byte vocab
        self.i2b = {i: b for b, i in self.b2i.items()}
        self.next_id = 256

    def _pair_stats(self, tokens):
        """Return {(a, b): count} for adjacent pairs in tokens."""
        stats = Counter()

        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            stats[pair] += 1

        return stats

    def _merge_pair(self, pair, tokens):
        """Replace every adjacent pair by a + b, scanning left to right."""
        merged = []
        i = 0

        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                merged.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1

        return merged

    def train(self, texts, min_freq=2):
        """Stop at vocab_size_target or when no pair reaches min_freq.
        Ties: the larger tuple wins. Fill self.merges, self.ranks[pair] = index,
        and self.b2i / self.i2b / self.next_id. Return self.merges.
        """

        # Convert each text into individual UTF-8 byte tokens
        sequences = [
            [bytes([b]) for b in text.encode("utf-8")]
            for text in texts
        ]

        while self.next_id < self.vocab_size_target:

            # Count adjacent pairs across all training sequences
            stats = Counter()
            for tokens in sequences:
                stats.update(self._pair_stats(tokens))

            if not stats:
                break

            # Select most frequent pair; larger tuple wins ties
            best_pair = max(stats, key=lambda p: (stats[p], p))

            if stats[best_pair] < min_freq:
                break

            # Record the learned merge and its priority
            self.ranks[best_pair] = len(self.merges)
            self.merges.append(best_pair)

            # Add the merged byte sequence to the vocabulary
            new_token = best_pair[0] + best_pair[1]
            self.b2i[new_token] = self.next_id
            self.i2b[self.next_id] = new_token
            self.next_id += 1

            # Apply this merge to every training sequence
            sequences = [
                self._merge_pair(best_pair, tokens)
                for tokens in sequences
            ]

        return self.merges

    def encode(self, text, k=None):
        """If k is given, use only merges with rank < k.
        Return a list of ids (from self.b2i).
        """
        sequence = [bytes([b]) for b in text.encode("utf-8")]
        merge_list = self.merges[:k] if k is not None else self.merges

        for pair in merge_list:
            sequence = self._merge_pair(pair, sequence)

        return [self.b2i[token] for token in sequence]

    def decode(self, ids):
        return b"".join(self.i2b[i] for i in ids).decode("utf-8", errors="replace")

    def vocab_size(self):
        return self.next_id


def bpe_decode_stream(tok, ids, flush=False):
    """Decode token IDs incrementally, returning one string per token."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pieces = []

    for token_id in ids:
        piece = decoder.decode(tok.i2b[token_id], final=False)
        pieces.append(piece)

    if flush and pieces:
        remaining = decoder.decode(b"", final=True)
        pieces[-1] += remaining

    return pieces


def apply_zwnj_policy(text, policy):
    """policy in {"keep", "space", "remove"}:
    keep   -> repeated ZWNJs collapse into one; ZWNJ next to whitespace is dropped
    space  -> ZWNJ becomes a space
    remove -> ZWNJ is deleted
    """
    if policy == "remove":
        return text.replace(Z, "")

    elif policy == "space":
        return text.replace(Z, " ")

    elif policy == "keep":
        text = re.sub(re.escape(Z) + r"+", Z, text)
        text = re.sub(r"(?<=\s)" + Z + r"|" + Z + r"(?=\s)", "", text)
        return text

    else:
        raise ValueError(f"Unknown policy: {policy}")
