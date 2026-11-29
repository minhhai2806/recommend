"""PyTorch fusion model and checkpoint inference for the storefront."""

import logging
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

LOGGER = logging.getLogger(__name__)


class Fusion(nn.Module):
    def __init__(self, products, users, dimensions, width=32):
        super().__init__()
        self.products = nn.Embedding(products + 1, width, padding_idx=0)
        self.users = nn.Embedding(users + 1, width, padding_idx=0)
        self.modalities = nn.ModuleList(
            nn.Sequential(nn.Linear(dimension, width, bias=False), nn.ReLU())
            for dimension in dimensions
        )
        self.head = nn.Sequential(
            nn.Linear(width * (3 + len(dimensions)), 64), nn.ReLU(),
            nn.Dropout(0.15), nn.Linear(64, 1),
        )

    def forward(self, users, products, history, features):
        parts = [self.users(users), self.products(products), history]
        parts.extend(projection(values) for projection, values in zip(self.modalities, features))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)

    def history(self, product_ids, weights):
        return (self.products(product_ids) * weights.unsqueeze(-1)).sum(dim=-2)


@lru_cache(maxsize=2)
def load_checkpoint(path, modified):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != 1:
            raise ValueError("Unknown checkpoint version")
        features = state["features"]
        ids = state["product_ids"]
        model = Fusion(len(ids), len(state["users"]), [matrix.shape[1] for matrix in features])
        model.load_state_dict(state["model"])
        model.eval()
        lookup = {pid: (i + 1, signature) for i, (pid, signature) in
                  enumerate(zip(ids, state["signatures"], strict=True))}
        return model, features, lookup, state["users"], state["image_count"]
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, KeyError, ValueError, TypeError) as error:
        LOGGER.warning("Unable to load fusion checkpoint %s: %s", path, error)
        return None


def predict(products, seeds, user_id):
    from shop_recommendations import product_signature

    path = Path(os.environ["SHOP_FUSION_CHECKPOINT"])
    try:
        modified = path.stat().st_mtime_ns
    except OSError:
        return None
    checkpoint = load_checkpoint(path, modified)
    if checkpoint is None:
        return None
    model, features, lookup, users, image_count = checkpoint
    positions, indices = [], []
    for position, product in enumerate(products):
        match = lookup.get(product["id"])
        if match and match[1] == product_signature(product):
            positions.append(position)
            indices.append(match[0])
    eligible = dict(zip(positions, indices))
    history = [(eligible[p], weight) for p, weight in seeds.items() if p in eligible]
    uid = users.get(f"shop:{user_id}", 0)
    if not positions or (not history and not uid):
        return None

    items = torch.tensor(indices, dtype=torch.long)
    with torch.inference_mode():
        if history:
            ids, weights = zip(*history)
            weights = torch.tensor(weights, dtype=torch.float32)
            context = model.history(torch.tensor(ids), weights / weights.sum())
        else:
            context = torch.zeros(model.products.embedding_dim)
        values = model(torch.full_like(items, uid), items, context.expand(len(items), -1),
                       [matrix[items - 1] for matrix in features])
    return positions, np.asarray(values.sigmoid().tolist()), image_count
