"""Compare the storefront's Hybrid and Fusion rankings on identical holdouts."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from shop_recommendations import (
    blend_fusion, collaborative, combine_hybrid, content_index, content_scores, normalize,
)
from train_fusion import fit_fusion, holdout_interactions, prepare_features, source_interactions

NAMES = ("Hybrid", "Hybrid + Fusion không ảnh", "Hybrid + Fusion có ảnh")


def benchmark(products, profiles, observed, heldout, models, torch):
    catalog = tuple((p["name"], p["description"], p["category"], p["brand"]) for p in products)
    matrix = content_index(catalog)
    zero_indexed = {u: {p - 1: w for p, w in profile.items()} for u, profile in profiles.items()}
    results = {name: [] for name in NAMES}
    tie_order = np.array(sorted(range(len(products)), key=lambda i: (
        -products[i]["catalog_reviews"], -products[i]["catalog_rating"], products[i]["id"],
    )))
    tie_rank = np.argsort(tie_order)
    with torch.inference_mode():
        for user, target in heldout.items():
            excluded = observed[user] - {target}
            candidates = np.array([i for i, p in enumerate(products)
                                   if i + 1 not in excluded and p["stock"] > 0])
            if len(candidates) < 10 or target - 1 not in candidates:
                continue
            profile = zero_indexed[user]
            started = perf_counter()
            content = cosine_similarity(matrix[list(profile)], matrix)
            text_scores = content_scores(content, profile)
            cf = collaborative(profile, (p for u, p in zero_indexed.items() if u != user), len(products))
            mask = np.ones(len(products), dtype=bool)
            mask[candidates] = False
            cf[mask] = 0
            hybrid = combine_hybrid(text_scores, normalize(cf))
            hybrid_ms = (perf_counter() - started) * 1000
            for name, model_data in zip(NAMES, (None, *models), strict=True):
                started = perf_counter()
                scores = hybrid.copy()
                if model_data:
                    model, features, users, _ = model_data
                    items = torch.tensor(candidates + 1)
                    ids = torch.tensor(list(profiles[user]))
                    weights = torch.tensor(list(profile.values()), dtype=torch.float32)
                    user_index = users[user] if user.startswith("shop:") else 0
                    context = model.history(ids, weights / weights.sum())
                    logits = model(torch.full_like(items, user_index), items,
                                   context.expand(len(items), -1), [f[items - 1] for f in features])
                    blend_fusion(scores, candidates, np.asarray(logits.sigmoid().tolist()))
                order = np.lexsort((tie_rank[candidates], -scores[candidates]))
                top = candidates[order[:10]]
                hit = int(target - 1 in top)
                elapsed = hybrid_ms + (perf_counter() - started) * 1000
                results[name].append((hit, elapsed))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, default=Path("instance/catalog-embeddings.npz"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1 or not args.embeddings.is_file():
        parser.error("Provide an existing embedding index and at least one training epoch.")
    import torch
    from app import app, train_data
    from shop import database

    torch.set_num_threads(2)
    with app.app_context():
        db = database()
        products = db.execute("SELECT * FROM products WHERE active=1 ORDER BY id").fetchall()
        indices = {p["id"]: i + 1 for i, p in enumerate(products)}
        profiles, observed = source_interactions(db, train_data, indices)

    heldout = holdout_interactions(profiles)
    if not heldout:
        parser.error("Need at least one user with two or more positive interactions.")
    models = []
    for include_images, name in zip((False, True), NAMES[1:], strict=True):
        print(f"\n{name}", file=sys.stderr)
        features, count = prepare_features(products, profiles, args.embeddings, include_images=include_images)
        if include_images and not count:
            parser.error("The embedding index has no matching product images.")
        models.append(fit_fusion(features, profiles, observed, len(products), args.epochs, torch))

    results = benchmark(products, profiles, observed, heldout, models, torch)
    sample_count = len(results["Hybrid"])
    if not sample_count:
        parser.error("No eligible users remained after checking inventory and candidate count.")
    print(f"Tập kiểm thử chung gồm **{sample_count} người dùng**. Giữ lại một sản phẩm tích cực mỗi người. "
          f"Hai mạng Fusion cùng train {args.epochs} epoch. Bản có ảnh dùng {count}/{len(products)} ảnh.")
    print(f"Tập train có **{len(profiles)} người dùng** và **{models[0][3]} cặp tích cực** "
          "sau khi giữ lại đáp án. Có 1 lần chia theo seed 17, không dùng tập validation riêng.")
    print()
    print("| Phương pháp | Trúng top 10 | Precision@10 | Recall@10 | F1@10 | TB (ms) | P95 (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, values in results.items():
        hits = sum(hit for hit, _ in values)
        recall = hits / sample_count
        precision = recall / 10
        f1 = 2 * recall / 11
        times = [elapsed for _, elapsed in values]
        print(f"| {name} | {hits}/{sample_count} | {precision:.2%} | {recall:.2%} | "
              f"{f1:.2%} | {np.mean(times):.2f} | {np.percentile(times, 95):.2f} |")
    print()
    print("Độ trễ là thời gian chấm điểm và xếp hạng offline. "
          "Số đo bỏ qua đọc dữ liệu, dựng TF-IDF, huấn luyện và xử lý HTTP.")


if __name__ == "__main__":
    main()
