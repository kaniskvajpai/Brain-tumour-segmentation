"""Hard-mask metrics, independent of TensorFlow and training framework."""
from collections import defaultdict
import numpy as np


def mask_counts(truth, prediction, threshold: float = 0.5) -> tuple[int, int, int]:
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    if truth.shape != prediction.shape:
        raise ValueError("Truth and prediction shapes must match")
    if not 0 <= threshold <= 1 or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Masks must be finite and threshold must be within [0,1]")
    truth = truth > 0.5
    pred = prediction >= threshold
    return int(np.count_nonzero(truth & pred)), int(np.count_nonzero(truth)), int(np.count_nonzero(pred))


def scores(counts: tuple[int, int, int]) -> dict[str, float]:
    """Use 1 for two empty masks, otherwise standard Dice/IoU with no large smoothing."""
    tp, target_size, predicted_size = counts
    total = target_size + predicted_size
    union = total - tp
    return {
        "dice": 2 * tp / total if total else 1.0,
        "iou": tp / union if union else 1.0,
    }


class Evaluation:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.patient_counts = defaultdict(lambda: [0, 0, 0])
        self.slice_scores = []
        self.positive_slice_scores = []
        self.negative_slices = 0
        self.false_positive_negative_slices = 0

    def add(self, patient, truth, prediction):
        c = mask_counts(truth, prediction, self.threshold)
        for j, value in enumerate(c):
            self.patient_counts[patient][j] += value
        s = scores(c)
        self.slice_scores.append(s)
        if c[1] > 0:
            self.positive_slice_scores.append(s)
        else:
            self.negative_slices += 1
            self.false_positive_negative_slices += int(c[2] > 0)

    def result(self) -> dict:
        if not self.slice_scores:
            raise ValueError("Cannot evaluate an empty test split")
        patient_scores = [scores(tuple(c)) for c in self.patient_counts.values()]
        def mean(values):
            if not values:
                return None
            return {k: float(np.mean([v[k] for v in values])) for k in ("dice", "iou")}
        return {
            "threshold": self.threshold,
            "participants": len(patient_scores),
            "slices": len(self.slice_scores),
            "positive_slices": len(self.positive_slice_scores),
            "negative_slices": self.negative_slices,
            "patient_macro": mean(patient_scores),
            "slice_macro_all": mean(self.slice_scores),
            "slice_macro_positive_ground_truth_only": mean(self.positive_slice_scores),
            "negative_slice_false_positive_rate": (
                self.false_positive_negative_slices / self.negative_slices
                if self.negative_slices else None
            ),
        }
