from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def evaluate_recommendations(
    data_path: Path | None = None,
    relevance_threshold: float = 4.0,
    top_k: int = 10,
) -> tuple[dict[str, float], int]:
    """Evaluate content recommendations with per-user leave-one-out holdouts."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    source_path = data_path or Path(__file__).resolve().parent / "models" / "clean_data.csv"
    evaluation_data = pd.read_csv(source_path)
    required_columns = {"ID", "ProdID", "Rating", "Tags"}
    missing_columns = required_columns.difference(evaluation_data.columns)
    if missing_columns:
        raise ValueError(f"Evaluation data is missing columns: {sorted(missing_columns)}")

    evaluation_data = evaluation_data.dropna(subset=["ID", "ProdID", "Rating"]).copy()
    evaluation_data["Tags"] = evaluation_data["Tags"].fillna("").astype(str)
    item_catalog = evaluation_data.drop_duplicates("ProdID").reset_index(drop=True)
    item_ids = item_catalog["ProdID"].tolist()
    item_positions = {item_id: position for position, item_id in enumerate(item_ids)}
    item_matrix = TfidfVectorizer(stop_words="english").fit_transform(item_catalog["Tags"])
    interactions = (
        evaluation_data.groupby(["ID", "ProdID"], as_index=False)["Rating"].mean()
    )
    positive_interactions = interactions[
        interactions["Rating"] >= relevance_threshold
    ]

    users_to_evaluate = []
    for user_id, relevant_rows in positive_interactions.groupby("ID"):
        relevant_items = sorted(
            item_id
            for item_id in relevant_rows["ProdID"].tolist()
            if item_id in item_positions
        )
        if len(relevant_items) < 2:
            continue

        holdout_count = max(
            1, min(len(relevant_items) - 1, int(np.ceil(len(relevant_items) * 0.2)))
        )
        held_out_items = set(relevant_items[-holdout_count:])
        seed_item = next(
            item for item in reversed(relevant_items) if item not in held_out_items
        )
        user_history = interactions.loc[
            (interactions["ID"] == user_id) & (interactions["Rating"] > 0),
            "ProdID",
        ]
        seen_training_items = set(user_history).difference(held_out_items)
        users_to_evaluate.append((seed_item, held_out_items, seen_training_items))

    if not users_to_evaluate:
        raise ValueError(
            "Not enough users with multiple relevant ratings for hold-out evaluation."
        )

    first_seed_position = item_positions[users_to_evaluate[0][0]]
    cosine_similarity(item_matrix[first_seed_position], item_matrix)

    user_scores = []
    response_times_ms = []
    for seed_item, held_out_items, seen_training_items in users_to_evaluate:
        started_at = perf_counter()
        seed_position = item_positions[seed_item]
        similarities = cosine_similarity(
            item_matrix[seed_position], item_matrix
        ).ravel()
        ranked_positions = np.argsort(similarities)[::-1]
        recommended_items = []

        for position in ranked_positions:
            candidate_item = item_ids[position]
            if (
                candidate_item not in seen_training_items
                and candidate_item != seed_item
            ):
                recommended_items.append(candidate_item)
            if len(recommended_items) == top_k:
                break

        response_times_ms.append((perf_counter() - started_at) * 1000)
        hits = len(set(recommended_items).intersection(held_out_items))
        precision = hits / top_k
        recall = hits / len(held_out_items)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        user_scores.append((precision, recall, f1))

    scores = np.asarray(user_scores)
    metrics = {
        f"Precision@{top_k} (macro)": float(scores[:, 0].mean()),
        f"Recall@{top_k} (macro)": float(scores[:, 1].mean()),
        f"F1@{top_k} (macro)": float(scores[:, 2].mean()),
        "Average response time (ms)": float(np.mean(response_times_ms)),
        "P95 response time (ms)": float(np.percentile(response_times_ms, 95)),
    }
    return metrics, len(users_to_evaluate)
