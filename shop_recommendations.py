"""Rank SQLite products using text similarity and implicit/explicit feedback."""

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LOGGER = logging.getLogger(__name__)

EVENT_WEIGHT = {"view": 0.25, "like": 0.65, "purchase": 1.0}


@lru_cache(maxsize=2)
def content_index(catalog):
    documents = [
        f"{name} {category} {category} {brand} {description}"
        for name, description, category, brand in catalog
    ]
    return TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b\w+\b").fit_transform(documents)


def product_signature(product):
    values = [product[field] for field in ("name", "description", "category", "brand", "image")]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


@lru_cache(maxsize=2)
def load_multimodal(path, modified):
    try:
        with np.load(path, allow_pickle=False) as index:
            ids, signatures, text, visual = (
                index["ids"], index["signatures"], index["text"], index["visual"]
            )
            if (ids.ndim != 1 or signatures.shape != ids.shape or text.ndim != 2
                    or visual.ndim != 2 or len(ids) != len(text) or len(ids) != len(visual)
                    or not np.isfinite(text).all() or not np.isfinite(visual).all()):
                raise ValueError("Invalid embedding dimensions or values")
            return {int(key): (i, signatures[i]) for i, key in enumerate(ids)}, text, visual
    except (OSError, KeyError, ValueError) as error:
        LOGGER.warning("Unable to load SHOP_MULTIMODAL_INDEX: %s", error)
        return None


def multimodal_content(products, seeds, content):
    filename = os.getenv("SHOP_MULTIMODAL_INDEX")
    if not filename:
        return False
    path = Path(filename)
    try:
        modified = path.stat().st_mtime_ns
    except OSError:
        return False
    embeddings = load_multimodal(path, modified)
    if embeddings is None:
        return False
    index, text, visual = embeddings
    positions = {}
    for position, product in enumerate(products):
        match = index.get(product["id"])
        if match and match[1] == product_signature(product):
            positions[position] = match[0]
    if not positions:
        return False
    eligible = list(positions)
    indexed = list(positions.values())
    image_available = np.any(visual[indexed], axis=1)
    used_images = False
    for row, seed in enumerate(seeds):
        if seed not in positions:
            continue
        anchor = positions[seed]
        semantic = np.clip(text[indexed] @ text[anchor], 0, 1)
        content[row, eligible] = 0.45 * content[row, eligible] + 0.55 * semantic
        if np.any(visual[anchor]):
            image_candidates = np.asarray(eligible)[image_available]
            image_score = np.clip(visual[np.asarray(indexed)[image_available]] @ visual[anchor], 0, 1)
            content[row, image_candidates] = 0.65 * content[row, image_candidates] + 0.35 * image_score
            used_images = used_images or any(candidate != seed for candidate in image_candidates)
    return used_images


def behavior(db, product_index, user_id):
    users = {}
    for row in db.execute("SELECT user_id, product_id, kind FROM interactions"):
        if row["product_id"] in product_index:
            evidence = users.setdefault(row["user_id"], {})
            column = product_index[row["product_id"]]
            evidence[column] = max(evidence.get(column, 0), EVENT_WEIGHT[row["kind"]])
    for row in db.execute("SELECT user_id, product_id, rating FROM reviews"):
        if row["product_id"] in product_index:
            users.setdefault(row["user_id"], {})[product_index[row["product_id"]]] = max(
                0, (row["rating"] - 2) / 3,
            )
    profile = users.pop(user_id, {})
    return profile, users.values()


def collaborative(profile, neighbors, size):
    rows, columns, values = [], [], []
    for index, neighbor in enumerate(neighbors):
        for product, weight in neighbor.items():
            if weight > 0:
                rows.append(index)
                columns.append(product)
                values.append(weight)
    if not values or not any(profile.values()):
        return np.zeros(size)
    target = csr_matrix(
        (list(profile.values()), ([0] * len(profile), list(profile))), shape=(1, size),
    )
    ratings = csr_matrix((values, (rows, columns)), shape=(rows[-1] + 1, size))
    similarity = cosine_similarity(target, ratings).ravel()
    top = np.argsort(similarity)[-30:]
    return np.asarray(similarity[top] @ ratings[top]).ravel()


def normalize(scores):
    maximum = scores.max()
    return scores / maximum if maximum > 0 else scores


def content_scores(content, seeds):
    return normalize(np.average(content, axis=0, weights=list(seeds.values())))


def combine_hybrid(content, collab):
    if collab.any():
        return 0.5 * (content + collab) if content.any() else collab
    return content


def blend_fusion(scores, selected, values):
    spread = np.ptp(values) if len(values) else 0
    if spread <= 0:
        return False
    fusion_scores = (values - values.min()) / spread
    scores[selected] = 0.6 * scores[selected] + 0.4 * fusion_scores
    return True


def recommend(db, user_id=None, product_id=None, limit=8):
    products = db.execute(
        "SELECT * FROM products WHERE active=1 ORDER BY id"
    ).fetchall()
    if not products:
        return [], "Đang thịnh hành"
    index = {product["id"]: position for position, product in enumerate(products)}
    scores = np.zeros(len(products))
    profile, neighbors = behavior(db, index, user_id) if user_id else ({}, ())
    anchor = index.get(product_id)
    seeds = {key: weight for key, weight in profile.items() if weight > 0}
    if anchor is not None:
        seeds[anchor] = 1
    used_images = False
    if seeds:
        catalog = tuple(
            (p["name"], p["description"], p["category"], p["brand"]) for p in products
        )
        matrix = content_index(catalog)
        content = cosine_similarity(matrix[list(seeds)], matrix)
        used_images = multimodal_content(products, seeds, content)
        scores = content_scores(content, seeds)
    collab = collaborative(profile, neighbors, len(products))
    for i, product in enumerate(products):
        if i == anchor or not product["stock"] or (anchor is None and i in profile):
            collab[i] = 0
    collab = normalize(collab)
    scores = combine_hybrid(scores, collab)
    source = "Gợi ý kết hợp" if collab.any() and seeds else (
        "Sản phẩm tương tự" if anchor is not None else "Dành cho bạn" if seeds else "Đang thịnh hành"
    )
    if used_images:
        source = "Gợi ý đa phương thức"
    candidates = [
        i for i, p in enumerate(products)
        if i != anchor and p["stock"] > 0 and (anchor is not None or i not in profile)
    ]
    if os.getenv("SHOP_FUSION_CHECKPOINT") and (seeds or user_id):
        try:
            from shop_fusion import predict
        except ImportError:
            LOGGER.warning("Install PyTorch to enable SHOP_FUSION_CHECKPOINT")
        else:
            prediction = predict(products, seeds, user_id)
            if prediction:
                positions, values, image_count = prediction
                candidate_set = set(candidates)
                usable = np.array([i in candidate_set for i in positions])
                selected = np.asarray(positions)[usable]
                values = values[usable]
                if blend_fusion(scores, selected, values):
                    source = "Gợi ý đa phương thức (Fusion)" if image_count else "Gợi ý từ mô hình Fusion"
    candidates.sort(key=lambda i: (
        -scores[i], -products[i]["catalog_reviews"], -products[i]["catalog_rating"], products[i]["id"],
    ))
    return [products[i] for i in candidates[:limit]], source
