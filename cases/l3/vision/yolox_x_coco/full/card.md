# V2 — YOLOX-X / COCO val2017

The formal panel contains 1,200 COCO val2017 images, selected by the fixed
hash-ranking rule in `meta.json`. Public self-check uses a separate 80-image
COCO train2017 panel with category coverage.

The candidate receives the current image after 640×640 BGR letterbox preprocessing
(fill 114, FP32, no division by 255). The reference applies confidence filtering
at 0.01 and classwise NMS at 0.65, returning at most 100 detections in a float32
`[1, Q, 6]` tensor: normalized `xyxy` boxes, scores and model class indices.

Annotations remain in the evaluator. It maps the 80 model class indices to COCO
category IDs and uses pycocotools COCOeval for bbox mAP@[.50:.95].
