# DINOv2 ViT-g/14 / CIFAR-100 kNN

V4 embeds a class-balanced CIFAR-100 panel with the exact DINOv2 processor and
CLS representation: 7,500 train reference images (75 per class) and 1,000 test
queries (10 per class). The evaluator performs cosine kNN with k=20 and
temperature 0.07 and reports test top-1 accuracy. Formal test labels remain
evaluator-only.

Self-check uses a smaller labeled train-only panel: the first five images per
class form a 500-image reference bank, and the next image per class forms 100
disjoint queries. Baseline and candidate each embed both groups and are compared
using the same kNN accuracy metric. This public quality check is separate from
timing; passing it does not guarantee a passing formal grade.
