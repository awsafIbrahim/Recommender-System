from __future__ import annotations

import re
import json
from dataclasses import dataclass
from typing import List, Sequence, Dict, Any, Optional, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    _NLTK_AVAILABLE = True
except Exception:
    _NLTK_AVAILABLE = False


def _ensure_nltk():
    if not _NLTK_AVAILABLE:
        return None, set()
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return WordNetLemmatizer(), set(stopwords.words("english"))


def default_clean(text: str) -> str:
    """
    Minimal, fast normalization for IR tasks.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
     # remove punctuation
    text = re.sub(r"[^\w\s]", " ", text) 
    text = re.sub(r"\s+", " ", text).strip()
    return text


@dataclass
class RecommenderConfig:
    text_col: str = "refined_title"
    id_col: str = "id"
    max_features: int = 50000
    min_df: int = 2
    ngram_range: tuple = (1, 2)
    use_lemmatization: bool = False


class ContentRecommender:
    """
    A lightweight content-based recommender using TF-IDF + cosine similarity.
    """
    def __init__(self, config: RecommenderConfig | None = None):
        self.config = config or RecommenderConfig()
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf = None
        self.df: Optional[pd.DataFrame] = None
        self._lemmatizer, self._stopwords = _ensure_nltk()

    # Preprocessing 
    def _tokenize(self, doc: str) -> str:
        doc = default_clean(doc)
        if self.config.use_lemmatization and self._lemmatizer is not None:
            tokens = []
            for w in doc.split():
                if self._stopwords and w in self._stopwords:
                    continue
                tokens.append(self._lemmatizer.lemmatize(w))
            return " ".join(tokens)
        return doc

    # Fit
    def fit(self, df: pd.DataFrame):
        if self.config.text_col not in df.columns:
            raise ValueError(f"Column '{self.config.text_col}' not found in DataFrame.")
        if self.config.id_col not in df.columns:
            raise ValueError(f"Column '{self.config.id_col}' not found in DataFrame.")

        self.df = df.copy()
        corpus = [self._tokenize(t) for t in self.df[self.config.text_col].astype(str).tolist()]

        self.vectorizer = TfidfVectorizer(
            max_features=self.config.max_features,
            min_df=self.config.min_df,
            ngram_range=self.config.ngram_range
        )
        self.tfidf = self.vectorizer.fit_transform(corpus)
        return self

    # Recommennd 
    def recommend_for_query(self, query: str, topk: int = 10) -> pd.DataFrame:
        if self.vectorizer is None or self.tfidf is None or self.df is None:
            raise RuntimeError("Model not fitted. Call fit(df) first.")
        q_vec = self.vectorizer.transform([self._tokenize(query)])
        sims = cosine_similarity(q_vec, self.tfidf)[0]
        idx = np.argsort(-sims)[:topk]
        out = self.df.iloc[idx].copy()
        out["score"] = sims[idx]
        return out[[self.config.id_col, self.config.text_col, "score"]]

    def recommend_for_id(self, item_id: Any, topk: int = 10, include_self: bool = False) -> pd.DataFrame:
        if self.vectorizer is None or self.tfidf is None or self.df is None:
            raise RuntimeError("Model not fitted. Call fit(df) first.")
        # locate index
        loc = self.df.index[self.df[self.config.id_col] == item_id]
        if len(loc) == 0:
            raise ValueError(f"id={item_id} not found.")
        i = int(loc[0])
        sims = cosine_similarity(self.tfidf[i], self.tfidf)[0]
        order = np.argsort(-sims)
        if not include_self:
            order = order[order != i]
        order = order[:topk]
        out = self.df.iloc[order].copy()
        out["score"] = sims[order]
        return out[[self.config.id_col, self.config.text_col, "score"]]

    # Evaluation
    @staticmethod
    def precision_at_k(recommended: Sequence[Any], relevant: set[Any], k: int) -> float:
        k = min(k, len(recommended))
        if k == 0:
            return 0.0
        hits = sum(1 for r in recommended[:k] if r in relevant)
        return hits / k

    @staticmethod
    def recall_at_k(recommended: Sequence[Any], relevant: set[Any], k: int) -> float:
        if len(relevant) == 0:
            return 0.0
        hits = sum(1 for r in recommended[:k] if r in relevant)
        return hits / len(relevant)

    @staticmethod
    def average_precision_at_k(recommended: Sequence[Any], relevant: set[Any], k: int) -> float:
        score = 0.0
        hits = 0
        for i, r in enumerate(recommended[:k], start=1):
            if r in relevant:
                hits += 1
                score += hits / i
        return score / max(1, min(len(relevant), k))

    def evaluate(self, qrels, topk: int = 10):
        """
        qrels format: [{"qid": <id of query item>, "relevant": [id1, id2, ...]}, ...]
        We take each qid as a query-by-id recommendation task.
        """
        if self.df is None:
            raise RuntimeError("Model not fitted. Call fit(df) first.")
        import numpy as np
        precs, recs, maps = [], [], []
        for qr in qrels:
            qid = qr["qid"]
            relevant = set(qr.get("relevant", []))
            rec_df = self.recommend_for_id(qid, topk=topk, include_self=False)
            rec_ids = rec_df[self.config.id_col].tolist()
            precs.append(self.precision_at_k(rec_ids, relevant, topk))
            recs.append(self.recall_at_k(rec_ids, relevant, topk))
            maps.append(self.average_precision_at_k(rec_ids, relevant, topk))
        return {
            "precision@k": float(np.mean(precs) if precs else 0.0),
            "recall@k": float(np.mean(recs) if recs else 0.0),
            "map@k": float(np.mean(maps) if maps else 0.0),
        }