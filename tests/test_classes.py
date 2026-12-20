from baselines.classes import (AITOD_MAPPED_COCO_INDICES, COCO_IDS, aitod_id,
                               coco_id, coco_index)


def test_coco_ids_are_the_80_sorted_ids():
    assert len(COCO_IDS) == 80
    assert list(COCO_IDS) == sorted(set(COCO_IDS))
    assert coco_id(0) == 1      # person
    assert coco_id(79) == 90    # toothbrush


def test_coco_index_is_inverse_of_coco_id():
    for i in range(80):
        assert coco_index(coco_id(i)) == i


def test_mapping_to_aitod():
    assert aitod_id(1) == 6     # person -> person
    assert aitod_id(3) == 5     # car -> vehicle
    assert aitod_id(6) == 5     # bus -> vehicle
    assert aitod_id(8) == 5     # truck -> vehicle
    assert aitod_id(9) == 3     # boat -> ship
    assert aitod_id(5) == 0     # airplane -> airplane
    assert aitod_id(4) is None  # motorcycle: left out
    assert aitod_id(17) is None # cat


def test_mapped_indices():
    assert AITOD_MAPPED_COCO_INDICES == (0, 2, 4, 5, 7, 8)
