"""Adapt an MMDetection 3.x test config for our runs.

Works on plain lists and dicts (MMEngine ConfigDicts are dicts), so it can be
tested without MMDetection.

adapt_test_pipeline drops LoadAnnotations (we run on images only) and, given a
scale factor, enlarges each image by that factor: it replaces every Resize
step, or inserts one after LoadImageFromFile when the config has none
(CornerNet's test pipeline only pads). Boxes come back in original image
pixels because MMDetection divides by the stored scale_factor; a
PackDetInputs step with an explicit meta_keys list (CornerNet's) gets
"scale_factor" added so that it is stored.

set_max_detections raises the per-image limits to k: max_per_img always;
corner_topk (CornerNet) and nms_pre (dense heads) only upwards.
"""
import copy


def adapt_test_pipeline(pipeline, scale_factor):
    out = [copy.deepcopy(s) for s in pipeline
           if not s["type"].endswith("LoadAnnotations")]
    if scale_factor is None:
        return out
    resize = {"type": "Resize", "scale_factor": float(scale_factor), "keep_ratio": True}
    resize_steps = [i for i, s in enumerate(out) if s["type"].endswith("Resize")]
    if resize_steps:
        for i in resize_steps:
            out[i] = dict(resize)
    else:
        loaders = [i for i, s in enumerate(out)
                   if s["type"].endswith("LoadImageFromFile")]
        if not loaders:
            raise ValueError("pipeline has no LoadImageFromFile step")
        out.insert(loaders[0] + 1, dict(resize))
    for step in out:
        keys = step.get("meta_keys")
        if step["type"].endswith("PackDetInputs") and keys is not None \
                and "scale_factor" not in keys:
            step["meta_keys"] = tuple(keys) + ("scale_factor",)
    return out


def set_max_detections(test_cfg, k):
    cfg = copy.deepcopy(test_cfg)
    cfg["max_per_img"] = k
    if "corner_topk" in cfg:
        cfg["corner_topk"] = max(cfg["corner_topk"], k)
    if "nms_pre" in cfg:
        cfg["nms_pre"] = max(cfg["nms_pre"], k)
    return cfg
