"""Class ids for COCO and AI-TOD-v2, and the COCO -> AI-TOD-v2 mapping.

COCO detectors output 80 contiguous class indices (0-79). COCO_IDS turns an
index into the COCO category id. The order is the sorted list of COCO ids,
the same as CenterNet's `_valid_ids` and MMDetection's COCO class order.

AI-TOD-v2 ids, from its annotation files: airplane 0, bridge 1,
storage-tank 2, ship 3, swimming-pool 4, vehicle 5, person 6, wind-mill 7.
The mapping is decided in docs/specs/baseline-runs-design.md (section 2).
"""

COCO_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)

AITOD_IDS = (0, 1, 2, 3, 4, 5, 6, 7)

# COCO category id -> AI-TOD-v2 category id
COCO_TO_AITOD = {
    1: 6,  # person -> person
    3: 5,  # car -> vehicle
    5: 0,  # airplane -> airplane
    6: 5,  # bus -> vehicle
    8: 5,  # truck -> vehicle
    9: 3,  # boat -> ship
}


def coco_id(index):
    """COCO category id of contiguous class index 0-79."""
    return COCO_IDS[index]


def coco_index(category_id):
    """Contiguous class index 0-79 of a COCO category id."""
    return COCO_IDS.index(category_id)


def aitod_id(coco_category_id):
    """AI-TOD-v2 id for a COCO category id, or None if it has none."""
    return COCO_TO_AITOD.get(coco_category_id)


AITOD_MAPPED_COCO_INDICES = tuple(sorted(coco_index(c) for c in COCO_TO_AITOD))
