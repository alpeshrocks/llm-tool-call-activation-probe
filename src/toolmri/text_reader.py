"""Rivals that see only the words of the request, never the model.

If these pick the tool as well as the hidden states do, the hidden states add nothing that the
request did not already say.
"""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from toolmri.vectors import IntArray, Scores, cosine, tool_vectors


def _words(text: str) -> list[str]:
    """Words and marks. Every number becomes one `#`, or the exact digits would be noise."""
    return re.findall(r"[a-z]+|#|[/.=?:]", re.sub(r"\d+", "#", text.lower()))


class WordReader:
    """Logistic regression, or nearest mean vector, on word and word-pair counts."""

    def __init__(self, requests: list[str], labels: IntArray, tools: int) -> None:
        self._counts = TfidfVectorizer(
            tokenizer=_words, token_pattern=None, lowercase=False, ngram_range=(1, 2)
        )
        features = self._counts.fit_transform(requests)
        self._model = LogisticRegression(alpha=0.1, max_iter=2000).fit(features, labels)
        dense = np.asarray(features.todense(), dtype=np.float32)
        self._means = tool_vectors(dense, labels, tools)

    def log_probabilities(self, requests: list[str]) -> Scores:
        out = self._model.predict_log_proba(self._counts.transform(requests))
        return np.asarray(out, dtype=np.float64)

    def similarities(self, requests: list[str]) -> Scores:
        """The same reader the tool vectors use, with word counts in place of hidden states."""
        dense = np.asarray(self._counts.transform(requests).todense(), dtype=np.float32)
        return cosine(dense, self._means)
