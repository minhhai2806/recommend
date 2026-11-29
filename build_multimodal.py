"""Build optional text and image embeddings for the SQLite catalog."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Local image directory. Use the product ID as filename stem.")
    parser.add_argument("output", type=Path, help="Output .npz path for SHOP_MULTIMODAL_INDEX.")
    args = parser.parse_args()
    if not args.images.is_dir() or args.output.suffix != ".npz":
        parser.error("Provide an existing image directory and an output ending in .npz.")

    try:
        import torch
        from PIL import Image, UnidentifiedImageError
        from sentence_transformers import SentenceTransformer
        from torchvision.models import ResNet50_Weights, resnet50
    except ImportError as error:
        parser.exit(1, f"Install torch, torchvision, Pillow and sentence-transformers first: {error}\n")

    from app import app
    from shop import database
    from shop_recommendations import product_signature

    with app.app_context():
        products = database().execute("SELECT * FROM products WHERE active=1 ORDER BY id").fetchall()
    images = {
        path.stem: path for path in sorted(args.images.iterdir())
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    }
    if not any(str(p["id"]) in images for p in products):
        parser.error("No local images match the active product IDs.")

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    text = encoder.encode(
        [f"{p['name']} {p['category']} {p['brand']} {p['description']}" for p in products],
        normalize_embeddings=True, show_progress_bar=True,
    )
    weights = ResNet50_Weights.DEFAULT
    transforms = weights.transforms()
    network = resnet50(weights=weights)
    network.fc = torch.nn.Identity()
    network.eval()
    visual = np.zeros((len(products), 2048), dtype=np.float32)
    batch, positions = [], []

    def encode_batch():
        with torch.inference_mode():
            features = network(torch.stack(batch))
            visual[positions] = torch.nn.functional.normalize(features).numpy()
        batch.clear()
        positions.clear()

    for position, product in enumerate(products):
        path = images.get(str(product["id"]))
        if path is None:
            continue
        try:
            with Image.open(path) as image:
                batch.append(transforms(image.convert("RGB")))
        except (UnidentifiedImageError, OSError) as error:
            print(f"Skipping {path.name}: {error}")
            continue
        positions.append(position)
        if len(batch) == 16:
            encode_batch()
    if batch:
        encode_batch()
    count = np.count_nonzero(np.any(visual, axis=1))
    if not count:
        parser.exit(1, "No valid product images could be encoded.\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, ids=[p["id"] for p in products],
                        signatures=[product_signature(p) for p in products], text=text, visual=visual)
    temporary.replace(args.output)
    print(f"Saved {len(products)} text embeddings and {count} image embeddings to {args.output}")


if __name__ == "__main__":
    main()
