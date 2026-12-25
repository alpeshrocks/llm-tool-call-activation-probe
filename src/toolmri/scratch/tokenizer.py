"""Byte-pair-encoding tokenizer, encode and decode only.

Copied and shortened from gpt-from-scratch-toolcalling (same author, MIT). The training code
stays there.
"""

import json
import re
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

CHUNK_PATTERN = r" ?[^\W\d_]+| ?\d| ?_+| ?[^\s\w]+|\s+"


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], special_tokens: list[str]) -> None:
        self._ranks = {pair: i for i, pair in enumerate(merges)}
        self._bytes = [bytes([i]) for i in range(256)]
        for a, b in merges:
            self._bytes.append(self._bytes[a] + self._bytes[b])
        self._special_base = len(self._bytes)
        self._special = {t: self._special_base + i for i, t in enumerate(special_tokens)}
        self._chunks = re.compile(CHUNK_PATTERN)
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("chunk_pattern") != CHUNK_PATTERN:
            raise ValueError("tokenizer file was trained with a different chunk pattern")
        return cls([(int(a), int(b)) for a, b in payload["merges"]], payload["special_tokens"])

    def __len__(self) -> int:
        return self._special_base + len(self._special)

    def special_id(self, token: str) -> int:
        return self._special[token]

    def encode(self, text: str) -> list[int]:
        """Encode plain text. Special-token strings in the text stay plain text."""
        ids: list[int] = []
        for chunk in self._chunks.findall(text):
            if chunk not in self._cache:
                self._cache[chunk] = self._encode_chunk(chunk.encode("utf-8"))
            ids.extend(self._cache[chunk])
        return ids

    def _encode_chunk(self, data: bytes) -> list[int]:
        ids = list(data)
        while len(ids) > 1:
            rank, pair = min(
                (self._ranks.get(pair, len(self._ranks)), pair) for pair in pairwise(ids)
            )
            if rank == len(self._ranks):
                break
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    merged.append(256 + rank)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        names = {i: t.encode("utf-8") for t, i in self._special.items()}
        data = b"".join(names[i] if i >= self._special_base else self._bytes[i] for i in ids)
        return data.decode("utf-8", errors="replace")
