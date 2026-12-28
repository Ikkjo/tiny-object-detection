"""Which AI-TOD-v2 images are cut from VisDrone2019-DET images, and from which VisDrone split.

AI-TOD-v2 takes its images from DOTA, xView, VisDrone, Airbus-Ship and DIOR.
A model trained on one of those source datasets may already have seen the
scenes in an AI-TOD-v2 test image, so its AI-TOD-v2 score would be inflated.
This script checks it for VisDrone: AI-TOD-v2 file names start with the
VisDrone image name (e.g. 9999970_00000_d_0000010__600_0.png), and the
VisDrone label file names say which VisDrone split each original belongs to.
It also counts file-name prefixes, which hint at the other sources ("P" for
DOTA).

Usage:
  python3 -I scripts/data_stats/aitod_source_overlap.py AITODV2_DIR VISDRONE_DIR
    AITODV2_DIR  folder with aitodv2_trainval.json and aitodv2_test.json
    VISDRONE_DIR folder with train/, val/ and test-dev/ VisDrone label .txt files
"""
import collections
import glob
import json
import os
import re
import sys

VISDRONE = re.compile(r"^(\d{7}_\d{5}_d_\d{7})")


def main(aitod_dir, visdrone_dir):
    split_of = {}
    for path in glob.glob(os.path.join(visdrone_dir, "*", "*.txt")):
        split_of[os.path.splitext(os.path.basename(path))[0]] = os.path.basename(os.path.dirname(path))
    print(f"VisDrone label files: {len(split_of)} {dict(collections.Counter(split_of.values()))}")

    for split in ("trainval", "test"):
        with open(os.path.join(aitod_dir, f"aitodv2_{split}.json")) as f:
            names = [im["file_name"] for im in json.load(f)["images"]]
        sources = [VISDRONE.match(n).group(1) for n in names if VISDRONE.match(n)]
        origin = collections.Counter(split_of.get(s, "not found") for s in sources)
        dota = sum(1 for n in names if n.startswith("P"))
        print(f"AI-TOD-v2 {split}: {len(names)} images; {len(sources)} cut from VisDrone "
              f"({len(sources) / len(names):.1%}), originals in {dict(origin)}; "
              f"{dota} with DOTA-style names (P....)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
