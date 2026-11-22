import numpy as np

from .fusion import mmr_select, normalize_scores


class GalleryReranker:
    def __init__(self, config):
        self.config = config

    def rank(self, gallery, query, visual, text, top_k, exclude_ids=(), exclude_hash=None, candidate_ids=None,
             include_image_paths=True, *, candidate_trace=None):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        composed_count = self.config.get("candidate_pool", 100)
        pool = max(top_k, composed_count)
        exclude_ids = tuple(exclude_ids)
        if candidate_ids is not None:
            candidate_ids = tuple(candidate_ids)
        initial = gallery.search(query, pool, exclude_ids, exclude_hash, candidate_ids,
                                 include_image_paths=False)
        if not initial:
            return []
        head, tail = initial[:composed_count], initial[composed_count:]
        head_ids = {row["image_id"] for row in head}
        initial_by_id = {row["image_id"]: row for row in initial}
        composed = np.asarray(query, dtype=np.float32).reshape(-1)
        composed = composed / np.linalg.norm(composed)
        for feature, key in ((visual, "visual_pool"), (text, "text_pool")):
            count = self.config.get(key, 0)
            if not count:
                continue
            for row in gallery.search(feature.reshape(1, -1), count, exclude_ids, exclude_hash, candidate_ids,
                                      include_image_paths=False):
                image_id = row["image_id"]
                if image_id in head_ids:
                    continue
                original = initial_by_id.get(image_id)
                if original is None:
                    vector = gallery.embeddings[gallery.row_by_id[image_id]]
                    original = {"image_id": image_id, "score": float(vector @ composed)}
                head.append(original)
                head_ids.add(image_id)
        if candidate_trace is not None:
            candidate_trace.extend(row["image_id"] for row in head)
        vectors = np.asarray(gallery.embeddings[[gallery.row_by_id[r["image_id"]] for r in head]])
        components = {"composed": np.array([r["score"] for r in head]),
                      "visual": vectors @ visual, "text": vectors @ text}
        weights = self.config.get("weights", {"composed": 0.7, "visual": 0.1, "text": 0.2})
        if set(weights) != set(components) or any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError("Invalid gallery reranking weights")
        scores = sum(weights[k] * normalize_scores(v, self.config.get("normalization", "minmax"))
                     for k, v in components.items()) / sum(weights.values())
        if self.config.get("mmr", False):
            order = mmr_select(scores, vectors, len(head), self.config.get("diversity_lambda", 0.9))
        else:
            order = np.lexsort((np.arange(len(head)), -scores))
        ranked = []
        for index in order:
            row = dict(head[index])
            row["cosine_score"] = row["score"]
            row["score"] = float(scores[index])
            row["score_type"] = "reranking_relevance"
            ranked.append(row)
            if len(ranked) == top_k:
                break
        # Retain every remaining gallery image for full-ranking MRR. No target
        # or ground-truth value enters reranking or candidate selection.
        for row in tail:
            if len(ranked) == top_k:
                break
            if row["image_id"] in head_ids:
                continue
            row = dict(row)
            row["cosine_score"] = row["score"]
            row["score_type"] = "cosine_tail"
            ranked.append(row)
        for i, row in enumerate(ranked):
            row["rank"] = i + 1
            if include_image_paths:
                row["image_path"] = str(gallery.image_path(row["image_id"]))
        return ranked

