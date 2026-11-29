"""Train a recommendation fusion network and export a storefront checkpoint."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from shop_recommendations import EVENT_WEIGHT, load_multimodal, product_signature


def prepare_features(products, interactions, index_path, *, include_images=True):
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import HashingVectorizer

    def hashed(documents, size):
        vectorizer = HashingVectorizer(n_features=size, alternate_sign=False)
        return vectorizer.transform(documents).toarray().astype(np.float32)

    documents = [f"{p['name']} {p['description']}" for p in products]
    metadata = hashed([f"{p['category']} {p['brand']}" for p in products], 64)
    text = np.zeros((len(products), 0), dtype=np.float32)
    visual = np.zeros((len(products), 0), dtype=np.float32)
    image_count = 0
    if index_path:
        embeddings = load_multimodal(index_path, index_path.stat().st_mtime_ns)
        if embeddings is None:
            raise ValueError("Unable to load the embedding index")
        lookup, source_text, source_visual = embeddings
        text = np.zeros((len(products), source_text.shape[1]), dtype=np.float32)
        visual = np.zeros((len(products), source_visual.shape[1]), dtype=np.float32)
        for i, product in enumerate(products):
            match = lookup.get(product["id"])
            if match and match[1] == product_signature(product):
                text[i], visual[i] = source_text[match[0]], source_visual[match[0]]
        image_count = int(np.count_nonzero(np.any(visual, axis=1)))
        if not image_count:
            raise ValueError("The index has no matching product images. Rebuild the embeddings.")

    rows, cols, weights = [], [], []
    for i, profile in enumerate(interactions.values()):
        for product, weight in profile.items():
            rows.append(i)
            cols.append(product - 1)
            weights.append(weight)
    matrix = csr_matrix((weights, (rows, cols)), shape=(len(interactions), len(products)))
    dimensions = min(24, len(products) - 1, len(interactions))
    graph = TruncatedSVD(dimensions, random_state=17).fit_transform(matrix.T).astype(np.float32)
    # Each modality receives its own projection in the fusion network.
    features = [hashed(documents, 128), metadata, graph]
    optional = (text, visual) if include_images else (text,)
    features.extend(matrix for matrix in optional if matrix.shape[1] and np.any(matrix))
    return features, image_count if include_images else 0


def source_interactions(db, historical, indices):
    interactions = defaultdict(dict)
    observed = defaultdict(set)

    def add(user, product, weight, replace=False):
        index = indices.get(product)
        if index is None:
            return
        observed[user].add(index)
        events = interactions[user]
        if replace or weight > events.get(index, 0):
            events[index] = weight

    for row in historical[["ID", "ProdID", "Rating"]].dropna().itertuples(index=False):
        if row.Rating > 0:
            add(f"walmart:{int(row.ID)}", int(row.ProdID), float(row.Rating >= 4))
    for row in db.execute("SELECT user_id, product_id, kind FROM interactions"):
        add(f"shop:{row['user_id']}", row["product_id"], EVENT_WEIGHT[row["kind"]])
    for row in db.execute("SELECT user_id, product_id, rating FROM reviews"):
        add(f"shop:{row['user_id']}", row["product_id"], max(0, (row["rating"] - 2) / 3), replace=True)
    positives = {
        user: {item: weight for item, weight in profile.items() if weight > 0}
        for user, profile in interactions.items() if any(profile.values())
    }
    return positives, observed


def batch_history(examples, profiles, torch):
    width = max(1, max((len(profiles[u]) for u, _, _ in examples), default=0))
    ids = np.zeros((len(examples), width), dtype=np.int64)
    weights = np.zeros_like(ids, dtype=np.float32)
    for i, (user, candidate, _) in enumerate(examples):
        history = [(item, weight) for item, weight in profiles[user].items() if item != candidate]
        for j, (item, weight) in enumerate(history):
            ids[i, j], weights[i, j] = item, weight
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    return (torch.frombuffer(ids, dtype=torch.long).reshape(ids.shape),
            torch.frombuffer(weights, dtype=torch.float32).reshape(weights.shape))


def evaluate(model, features, profiles, heldout, users, observed, item_count, torch):
    hits, latencies = [], []
    with torch.inference_mode():
        for user, target in heldout.items():
            start = perf_counter()
            candidates = [i for i in range(1, item_count + 1)
                          if i == target or i not in observed[user]]
            items = torch.tensor(candidates)
            values = profiles[user]
            ids = torch.tensor(list(values))
            weights = torch.tensor(list(values.values()), dtype=torch.float32)
            context = model.history(ids, weights / weights.sum())
            user_index = users[user] if user.startswith("shop:") else 0
            logits = model(torch.full_like(items, user_index), items,
                           context.expand(len(items), -1), [f[items - 1] for f in features])
            ranked = items[logits.topk(min(10, len(items))).indices].tolist()
            hits.append(float(target in ranked))
            latencies.append((perf_counter() - start) * 1000)
    if hits:
        return float(np.mean(hits)), float(np.mean(latencies)), float(np.percentile(latencies, 95))
    return None


def holdout_interactions(profiles):
    rng = np.random.default_rng(17)
    heldout = {}
    for user, profile in profiles.items():
        if len(profile) > 1:
            item = int(rng.choice(sorted(profile)))
            heldout[user] = item
            del profile[item]
    return heldout


def fit_fusion(matrices, profiles, observed, item_count, epochs, torch):
    from shop_fusion import Fusion

    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    features = [
        torch.frombuffer(np.ascontiguousarray(matrix), dtype=torch.float32)
        .reshape(matrix.shape).clone()
        for matrix in matrices
    ]
    users = {name: i + 1 for i, name in enumerate(profiles)}
    model = Fusion(item_count, len(users), [f.shape[1] for f in features])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_function = torch.nn.BCEWithLogitsLoss()
    positives = [(user, item, weight) for user, profile in profiles.items()
                 for item, weight in profile.items()]
    negatives = {u: np.array([p for p in range(1, item_count + 1) if p not in observed[u]])
                 for u in profiles}
    for epoch in range(epochs):
        examples = positives.copy()
        examples.extend((u, int(rng.choice(negatives[u])), 0.)
                        for u, _, _ in positives if len(negatives[u]))
        rng.shuffle(examples)
        model.train()
        total = 0.
        for offset in range(0, len(examples), 128):
            batch = examples[offset:offset + 128]
            history, weights = batch_history(batch, profiles, torch)
            ids = torch.tensor([users[u] for u, _, _ in batch])
            ids[torch.rand(len(ids)) < 0.35] = 0  # Train for new storefront users too.
            items = torch.tensor([item for _, item, _ in batch])
            labels = torch.tensor([weight for _, _, weight in batch], dtype=torch.float32)
            logits = model(ids, items, model.history(history, weights),
                           [matrix[items - 1] for matrix in features])
            loss = loss_function(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"Epoch {epoch + 1}/{epochs} BCE={total / len(examples):.4f}", flush=True, file=sys.stderr)

    model.eval()
    return model, features, users, len(positives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--embeddings", type=Path, help="Index generated by build_multimodal.py")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least one")
    try:
        import torch
    except ImportError as error:
        parser.exit(1, f"Install PyTorch with python -m pip install torch: {error}\n")

    from app import app, train_data
    from shop import database

    torch.set_num_threads(2)
    with app.app_context():
        db = database()
        products = db.execute("SELECT * FROM products WHERE active=1 ORDER BY id").fetchall()
        indices = {p["id"]: i + 1 for i, p in enumerate(products)}
        profiles, observed = source_interactions(db, train_data, indices)
    if not profiles or len(products) < 2:
        parser.error("Training requires positive interactions and at least two products.")

    heldout = holdout_interactions(profiles)

    matrices, image_count = prepare_features(products, profiles, args.embeddings)
    model, features, users, positive_count = fit_fusion(
        matrices, profiles, observed, len(products), args.epochs, torch,
    )
    metrics = evaluate(model, features, profiles, heldout, users, observed, len(products), torch)
    if metrics is not None:
        recall, mean_ms, p95 = metrics
        print(f"Holdout {len(heldout)} users | Precision@10={recall / 10:.4f} | "
              f"Recall@10={recall:.4f} | F1@10={2 * recall / 11:.4f} | "
              f"Mean={mean_ms:.2f} ms | P95={p95:.2f} ms")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.pt")
    torch.save({
        "version": 1, "features": features, "model": model.state_dict(),
        "product_ids": list(indices), "signatures": [product_signature(p) for p in products],
        "users": users, "image_count": image_count,
    }, temporary)
    temporary.replace(args.output)
    print(f"Saved {args.output} | {len(users)} users | {positive_count} train positives | {image_count} images")


if __name__ == "__main__":
    main()
