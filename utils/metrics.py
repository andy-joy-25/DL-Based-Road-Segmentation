def metrics(predictions, targets):
    """
    Computes metrics.

    Args:
        predictions: Tensor of shape [B, 1, H, W]: raw output or logits of the model.
        targets: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        metrics: Tuple of metrics (accuracy, precision, recall, f1, iou, dice).
    """
    acc = pixel_accuracy(predictions, targets)
    precision, recall, f1 = precision_recall_f1(predictions, targets)
    iou = intersection_over_union(predictions, targets)
    dice = dice_coefficient(predictions, targets)

    return acc, precision, recall, f1, iou, dice


# Pixel Accuracy
def pixel_accuracy(predictions, targets):
    """
    Computes pixel accuracy.

    Args:
        predictions: Tensor of shape [B, 1, H, W]: raw output or logits of the model.
        targets: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        accuracy: Pixel accuracy.
    """
    correct_pixels = (predictions == targets).sum().item()
    total_pixels = targets.numel()

    return correct_pixels / total_pixels


# Precision, Recall, and F1 Score
def precision_recall_f1(predictions, targets):
    """
    Computes precision, recall, and F1-Score.

    Args:
        predictions: Tensor of shape [B, 1, H, W]: predictions of the model
        targets: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        precision: Precision value.
        recall: Recall value.
        f1: F1-Score value.
    """
    true_positives = ((predictions == 1) & (targets == 1)).sum().item()
    false_positives = ((predictions == 1) & (targets == 0)).sum().item()
    false_negatives = ((predictions == 0) & (targets == 1)).sum().item()

    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0
    )
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return precision, recall, f1


# Intersection over Union (IoU)
def intersection_over_union(predictions, targets):
    """
    Calculate Intersection over Union (IoU) for binary semantic segmentation.

    Args:
        predictions: Tensor of shape [B, 1, H, W]: raw output or logits of the model.
        targets: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        iou: Intersection over Union (IoU) metric.
    """

    true_positives = ((predictions == 1) & (targets == 1)).sum().item()
    false_positives = ((predictions == 1) & (targets == 0)).sum().item()
    false_negatives = ((predictions == 0) & (targets == 1)).sum().item()

    return (
        true_positives / (true_positives + false_positives + false_negatives)
        if (true_positives + false_positives + false_negatives) > 0
        else 0
    )


# Dice Coefficient
def dice_coefficient(predictions, targets):
    """
    Calculate Dice Coefficient for binary semantic segmentation.

    Args:
        predictions: Tensor of shape [B, 1, H, W]: raw output or logits of the model.
        targets: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        dice_coefficient: Dice Coefficient metric.
    """

    true_positives = ((predictions == 1) & (targets == 1)).sum().item()
    false_positives = ((predictions == 1) & (targets == 0)).sum().item()
    false_negatives = ((predictions == 0) & (targets == 1)).sum().item()

    return (
        2 * true_positives / (2 * true_positives + false_positives + false_negatives)
        if (2 * true_positives + false_positives + false_negatives) > 0
        else 0
    )


# Receiver Operating Characteristic (ROC) Curve
# Area Under the Curve (AUC)
