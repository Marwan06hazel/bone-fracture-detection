"""Prepare X-ray images from the original ZIP or extracted dataset."""
import argparse
import hashlib
import io
import re
import zipfile
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

IMG_SIZE = 64
LABELS = {"not fractured": 0, "fractured": 1}
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def preprocess_image(source):
    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        # Preserve aspect ratio rather than stretching anatomy.
        img = ImageOps.pad(img, (IMG_SIZE, IMG_SIZE),
                           method=Image.Resampling.BILINEAR, color=0)
        return np.asarray(img, dtype=np.float32).reshape(-1) / 255.0

def original_name(name):
    # Group explicitly named rotated copies, across original splits.
    stem = Path(name).stem.lower()
    return re.sub(r"(?:[-_ ]rotated\\d*)+$", "", stem)

def entries(source):
    source = Path(source)
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                path = Path(name)
                if path.suffix.lower() in EXTENSIONS and path.parent.name in LABELS:
                    yield name, archive.read(name)
    else:
        for path in sorted(source.rglob("*")):
            if path.suffix.lower() in EXTENSIONS and path.parent.name in LABELS:
                yield str(path), path.read_bytes()

def load_dataset(source):
    records = {}
    conflicts = set()
    corrupt = duplicates = 0
    # Union-find connects identical files and filename-related variants.
    parent = {}
    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(a, b):
        parent[root(a)] = root(b)

    for name, raw in entries(source):
        label = LABELS[Path(name).parent.name]
        digest = hashlib.sha256(raw).hexdigest()
        group = (label, original_name(name))
        if digest in records:
            duplicates += 1
            old_label, _, old_group = records[digest]
            union(group, old_group)
            if old_label != label:
                conflicts.add(digest)
            continue
        try:
            vector = preprocess_image(io.BytesIO(raw))
        except (OSError, ValueError, SyntaxError):
            corrupt += 1
            continue
        records[digest] = (label, vector, group)
        root(group)

    # Exclude ambiguous exact duplicates rather than choosing a label.
    bad_groups = {root(records[d][2]) for d in conflicts}
    X, y, groups = [], [], []
    group_ids = {}
    for label, vector, group in records.values():
        key = root(group)
        if key in bad_groups:
            continue
        X.append(vector)
        y.append(label)
        groups.append(group_ids.setdefault(key, len(group_ids)))
    print("Corrupt entries:", corrupt, "Duplicate valid entries:", duplicates)
    print("Conflicting hashes:", len(conflicts), "Excluded unique images in conflicting groups:",
          len(records)-len(X))
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32).reshape(-1,1), np.asarray(groups)

def split_dataset(X, y, groups):
    # Seven group-aware folds: five train, one validation, one test.
    # Select two distinct folds closest to the desired size and class balance.
    labels = y.ravel()
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [test for _, test in splitter.split(X, labels, groups)]
    def score(idx):
        return abs(len(idx)/len(X)-.15) + abs(labels[idx].mean()-labels.mean())
    order = sorted(range(7), key=lambda i: score(folds[i]))
    val, test = folds[order[0]], folds[order[1]]
    train = np.concatenate([folds[i] for i in order[2:]])
    rng = np.random.default_rng(SEED)
    for idx in (train, val, test):
        rng.shuffle(idx)
    assert not (set(groups[train]) & set(groups[val]))
    assert not (set(groups[train]) & set(groups[test]))
    assert not (set(groups[val]) & set(groups[test]))
    result = {}
    for name, idx in (("train", train), ("val", val), ("test", test)):
        result["X_"+name], result["y_"+name] = X[idx], y[idx]
        print(name, X[idx].shape, "class counts:", np.bincount(labels[idx].astype(int), minlength=2))
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", default="archive.zip")
    parser.add_argument("--output", default="processed_data.npz")
    args = parser.parse_args()
    X, y, groups = load_dataset(args.source)
    data = split_dataset(X, y, groups)
    np.savez_compressed(args.output, **data)
    print("Saved:", args.output)

if __name__ == "__main__":
    main()
