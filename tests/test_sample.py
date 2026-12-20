from baselines.sample import pick_sample


def make(n_images):
    images = [{"id": i} for i in range(n_images)]
    # image i has i objects, so the densest images have the highest ids
    anns = [{"image_id": i, "iscrowd": 0} for i in range(n_images) for _ in range(i)]
    return images, anns


def test_same_seed_same_sample():
    images, anns = make(200)
    a = pick_sample(images, anns, n=50, seed=0, dense_share=0.5)
    b = pick_sample(images, anns, n=50, seed=0, dense_share=0.5)
    assert a == b
    assert len(a) == 50 and len(set(a)) == 50


def test_dense_half_comes_from_densest_images():
    images, anns = make(200)
    sample = pick_sample(images, anns, n=50, seed=0, dense_share=0.5)
    # dense pool = top 25 (n_dense) or top 10 % (20), whichever is larger: ids 175-199
    assert sum(1 for i in sample if i >= 175) >= 25


def test_no_dense_share():
    images, anns = make(100)
    sample = pick_sample(images, anns, n=10, seed=1, dense_share=0.0)
    assert len(sample) == 10


def test_crowd_boxes_do_not_count():
    images = [{"id": 0}, {"id": 1}]
    anns = [{"image_id": 0, "iscrowd": 1}] * 5 + [{"image_id": 1, "iscrowd": 0}]
    assert pick_sample(images, anns, n=1, seed=0, dense_share=1.0) == [1]
