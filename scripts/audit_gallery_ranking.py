"""Pair gallery-only profiles on an independently sampled set of full-gallery Fashion-IQ queries."""

import argparse
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from keds.evaluation.datasets import fashioniq, require_full_gallery
from keds.evaluation.metrics import category_macro
from keds.evaluation.statistics import compare_experiments
from keds.gallery.repository import Gallery
from keds.inference import KEDsEngine
from keds.models.clip_encoder import rgb_image
from keds.rag.gallery_reranking import GalleryReranker
from keds.utils.io import read_json, sha256, write_json

CATEGORIES = ("dress", "shirt", "toptee")
VARIANTS = ("gallery_rerank", "gallery_rerank_200", "gallery_union", "gallery_union_text")
SEED = 999


def sample_queries(queries, assignments, phase, limit):
    matched = [query for query in queries if assignments[query.query_id] == phase]
    return sorted(matched, key=lambda q: hashlib.sha256(f"{SEED}:gallery:{q.query_id}".encode()).digest())[:limit]


def evaluate_category(engine, gallery, queries, rerankers, batch_size):
    observations = {profile: [] for profile in rerankers}

    def decode(query):
        return rgb_image(gallery.image_path(query.reference_id))

    with ThreadPoolExecutor(max_workers=min(8, batch_size)) as pool:
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            begin = time.perf_counter()
            composed, visual, text = engine.encode_gallery_features(
                list(pool.map(decode, batch)), [q.modification for q in batch]
            )
            encoding_ms = (time.perf_counter() - begin) * 1000 / len(batch)
            for q, embedding, image_vector, text_vector in zip(batch, composed, visual, text):
                features = embedding.unsqueeze(0), image_vector.numpy(), text_vector.numpy()
                for profile, reranker in rerankers.items():
                    trace = []
                    begin = time.perf_counter()
                    if reranker is None:
                        rows = gallery.search(features[0], len(gallery.records), include_image_paths=False)
                    else:
                        rows = reranker.rank(gallery, *features, len(gallery.records), include_image_paths=False,
                                             candidate_trace=trace)
                    search_ms = (time.perf_counter() - begin) * 1000
                    ids = [row["image_id"] for row in rows]
                    if len(ids) != len(gallery.records) or len(set(ids)) != len(ids):
                        raise ValueError(f"Incomplete or duplicate full ranking for {q.query_id}/{profile}")
                    observations[profile].append({
                        "query_id": q.query_id, "reference_id": q.reference_id, "target_id": q.target_id,
                        "target_rank": ids.index(q.target_id) + 1, "top_5": ids[:5],
                        "candidate_count": len(trace), "target_in_candidates": q.target_id in trace,
                        "encoding_ms": encoding_ms, "search_ms": search_ms,
                    })
            if (start // batch_size + 1) % 4 == 0 or start + len(batch) == len(queries):
                print(f"{gallery.gallery_id}: {start + len(batch)}/{len(queries)}", flush=True)
    return observations


def summarize(rows, baseline):
    ranks = np.array([row["target_rank"] for row in rows])
    metrics = {f"R@{k}": float((ranks <= k).mean() * 100) for k in (1, 5, 10, 50, 100, 200)}
    metrics["MRR"] = float((1 / ranks).mean())
    timings = np.array([[row["encoding_ms"], row["search_ms"]] for row in rows])
    summary = {"metrics": metrics, "queries": len(rows), "diagnostics": rows,
               "p95_ms": {"batch_encoding_plus_full_ranking": float(np.percentile(timings.sum(1), 95)),
                          "full_ranking": float(np.percentile(timings[:, 1], 95))}}
    if rows[0]["candidate_count"]:
        summary["candidate_pool"] = {
            "mean_size": float(np.mean([row["candidate_count"] for row in rows])),
            "recall": float(np.mean([row["target_in_candidates"] for row in rows]) * 100),
            "e0_recall_at_same_size": float(np.mean([
                base["target_rank"] <= row["candidate_count"] for base, row in zip(baseline, rows)
            ]) * 100),
        }
    return summary


def run(config, data_root, gallery_root, partition_file, phase, output, profile=None, limit=None, batch_size=16):
    if (phase, profile) != ("development", None) and (phase != "holdout" or profile not in VARIANTS):
        raise ValueError("Use development for all variants or holdout with one locked variant")
    if limit is None:
        limit = 96 if phase == "development" else 400
    if limit < 1 or batch_size < 1:
        raise ValueError("Sample and batch sizes must be positive")
    groups = {}
    partition = read_json(partition_file)
    assignments = partition["assignments"]
    all_ids = set()
    for name in CATEGORIES:
        queries, ids, provenance = fashioniq(data_root, name, "val")
        all_ids.update(query.query_id for query in queries)
        gallery = Gallery(Path(gallery_root) / name)
        require_full_gallery(gallery, ids)
        selected = sample_queries(queries, assignments, phase, limit)
        if not selected or any(query.target_id not in gallery.by_id for query in selected):
            raise ValueError(f"Missing targets or queries for {name}/{phase}")
        groups[name] = (gallery, selected, provenance)
    if set(assignments) != all_ids:
        raise ValueError("Partition does not match benchmark query IDs")

    engine = KEDsEngine(config)
    variants = VARIANTS if phase == "development" else (profile,)
    rerankers = {"E0": None, **{name: GalleryReranker(engine.settings(name)["gallery_reranking"]) for name in variants}}
    results = {name: {"categories": {}} for name in rerankers}
    report = {"phase": phase, "samples_per_category": limit, "seed": SEED,
              "partitions_sha256": sha256(partition_file),
              "historical_tuning_overlap_verified": partition.get("historical_tuning_overlap_verified", False),
              "model": engine.info(), "profiles": results, "batch_size": batch_size}
    for name, (gallery, queries, provenance) in groups.items():
        if (gallery.manifest["backbone"], gallery.manifest["clip_revision"]) != (
            engine.clip.backbone, engine.clip.revision
        ):
            raise ValueError("Gallery CLIP version mismatch")
        rows = evaluate_category(engine, gallery, queries, rerankers, batch_size)
        for profile, values in rows.items():
            summary = summarize(values, rows["E0"])
            summary.update(gallery_version=gallery.version, gallery_count=len(gallery.records),
                           provenance=provenance, reference_policy="keep_full_gallery", protocol="full_gallery")
            results[profile]["categories"][name] = summary
            print(f"{name} {profile}: {summary['metrics']} {summary.get('candidate_pool', '')}", flush=True)
        write_json(output, report)
    for name, result in results.items():
        result["macro_metrics"] = category_macro({cat: row["metrics"] for cat, row in result["categories"].items()})
        if name != "E0":
            result["paired_ci"] = compare_experiments(results["E0"], result, seed=SEED)
        print(f"{name} macro: {result['macro_metrics']} {result.get('paired_ci', '')}", flush=True)
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--gallery-root", required=True)
    parser.add_argument("--partitions", default=str(ROOT / "configs/query_partitions.json"))
    parser.add_argument("--phase", choices=("development", "holdout"), required=True)
    parser.add_argument("--profile", choices=VARIANTS)
    parser.add_argument("--samples-per-category", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.config, args.data_root, args.gallery_root, args.partitions, args.phase, args.output,
        args.profile, args.samples_per_category, args.batch_size)
