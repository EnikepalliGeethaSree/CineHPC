#!/usr/bin/env python3
"""
End-to-end smoke test against a RUNNING server (local, Docker or cloud).

    python app/app.py                                   # in another terminal
    python test_system.py                               # default http://localhost:5000
    python test_system.py http://<ec2-ip>:5000          # a deployed instance

Checks the model files (when run next to models/), the health endpoint, and
that recommendations are real, personalised and exclude already-rated movies.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000").rstrip("/")
ROOT = os.path.dirname(os.path.abspath(__file__))
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def test_model_files():
    models = os.path.join(ROOT, "models")
    if not os.path.isdir(models):
        print("(no local models/ directory - skipping file checks)")
        return
    for f in ["metadata.json", "metrics.json", "run_info.json", "interactions.npz", "content_features.npz",
              "collaborative_model.pkl", "content_model.pkl", "hybrid_model.pkl",
              "embeddings/user_embeddings.npy", "embeddings/item_embeddings.npy",
              "embeddings/implicit_user_embeddings.npy", "embeddings/implicit_item_embeddings.npy"]:
        path = os.path.join(models, f)
        check(f"model file {f}", os.path.exists(path) and os.path.getsize(path) > 0)


def test_server():
    try:
        health = get("/health")
    except (urllib.error.URLError, OSError) as exc:
        check("server reachable", False, f"{exc} - start it with: python app/app.py")
        return
    check("health", health.get("models_loaded") is True, json.dumps(health))

    recs = {}
    for uid in (1, 5, 414):
        t0 = time.perf_counter()
        data = get(f"/api/recommend?user_id={uid}&top_n=10")
        ms = 1000 * (time.perf_counter() - t0)
        titles = [m["title"] for m in data["recommendations"]]
        recs[uid] = {m["item_id"] for m in data["recommendations"]}
        rated = {m["item_id"] for m in get(f"/api/users/{uid}/history?limit=5000")["history"]}
        check(f"user {uid}: 10 recommendations in {ms:.0f} ms", len(titles) == 10, ", ".join(titles[:3]) + " ...")
        check(f"user {uid}: no already-rated movie recommended", not (recs[uid] & rated))
    check("recommendations are personalised", len({frozenset(v) for v in recs.values()}) == 3)

    sim = get("/api/similar_items?item_id=1&top_n=5")
    check("similar to Toy Story", sim["count"] == 5, ", ".join(m["title"] for m in sim["similar_items"]))

    stats = get("/api/stats")
    tm = stats.get("test_metrics")
    check("evaluation metrics available", tm is not None)
    if tm:
        print(f"       test RMSE {tm['rating_prediction']['als']['rmse']:.4f}, "
              f"hybrid NDCG@10 {tm['ranking']['hybrid']['ndcg@10']:.4f}, "
              f"popularity NDCG@10 {tm['ranking']['popular']['ndcg@10']:.4f}")


if __name__ == "__main__":
    print(f"Testing {BASE_URL}\n")
    test_model_files()
    test_server()
    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
    sys.exit(1 if failures else 0)
