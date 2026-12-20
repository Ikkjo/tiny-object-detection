"""Pick the fixed sample of images whose heatmaps are saved.

A share of the sample (dense_share) is drawn from the densest images (the top
10 % by object count, or the top n_dense if that is more); the rest is drawn
from all other images. Crowd boxes don't count. Same seed, same sample.

Usage:
  python3 scripts/baselines/sample.py ann.json --n 50 --seed 0 \
      --dense-share 0.5 --out sample.json
"""
import argparse
import collections
import json
import random


def pick_sample(images, annotations, n, seed, dense_share, dense_pool_share=0.1):
    ids = sorted(img["id"] for img in images)
    counts = collections.Counter(a["image_id"] for a in annotations
                                 if not a.get("iscrowd", 0))
    rng = random.Random(seed)
    n_dense = int(round(n * dense_share))
    by_count = sorted(ids, key=lambda i: (-counts[i], i))
    pool_size = max(n_dense, int(len(ids) * dense_pool_share))
    dense = rng.sample(by_count[:pool_size], n_dense) if n_dense else []
    taken = set(dense)
    rest = rng.sample([i for i in ids if i not in taken], n - n_dense)
    return sorted(dense + rest)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ann")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dense-share", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.ann) as f:
        data = json.load(f)
    ids = pick_sample(data["images"], data["annotations"], args.n, args.seed,
                      args.dense_share)
    with open(args.out, "w") as f:
        json.dump({"annotation_file": args.ann, "n": args.n, "seed": args.seed,
                   "dense_share": args.dense_share, "image_ids": ids}, f, indent=1)
    print(f"{len(ids)} images -> {args.out}")


if __name__ == "__main__":
    main()
