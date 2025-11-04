import torch


def iou_loss(logits, target):
    """
    Computes the IoU loss for binary segmentation tasks.

    Args:
        logits: Tensor of shape [B, 1, H, W]: raw output or logits of the model.
        target: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        io_loss: The negative jaccard loss.
    """
    true_1_hot = (
        torch.eye(2, device=target.device)[target.squeeze(1).long()]
        .permute(0, 3, 1, 2)
        .float()
    )
    true_1_hot = torch.cat([true_1_hot[:, 1:2, :, :], true_1_hot[:, 0:1, :, :]], dim=1)

    pos_prob = torch.sigmoid(logits)
    neg_prob = 1 - pos_prob
    probas = torch.cat([pos_prob, neg_prob], dim=1)

    intersection = torch.sum(
        probas * true_1_hot, (0,) + tuple(range(2, target.ndimension()))
    )
    union = (
        torch.sum(probas + true_1_hot, (0,) + tuple(range(2, target.ndimension())))
        - intersection
    )

    iou_loss = (intersection / (union + 1e-7)).mean()
    return 1 - iou_loss


def dice_loss(logits, target):
    """
    Computes the Sørensen–Dice loss for binary segmentation tasks.

    Args:
        logits: Tensor of shape [B, 1, H, W]: raw output or logits of the model.
        target: Tensor of shape [B, 1, H, W]: ground truth label mask.
    Returns:
        dice_loss: The negative dice loss.
    """
    true_1_hot = (
        torch.eye(2, device=target.device)[target.squeeze(1).long()]
        .permute(0, 3, 1, 2)
        .float()
    )
    true_1_hot = torch.cat([true_1_hot[:, 1:2, :, :], true_1_hot[:, 0:1, :, :]], dim=1)

    pos_prob = torch.sigmoid(logits)
    neg_prob = 1 - pos_prob
    probas = torch.cat([pos_prob, neg_prob], dim=1)

    intersection = torch.sum(
        probas * true_1_hot, (0,) + tuple(range(2, target.ndimension()))
    )
    cardinality = torch.sum(
        probas + true_1_hot, (0,) + tuple(range(2, target.ndimension()))
    )

    dice_loss = (2.0 * intersection / (cardinality + 1e-7)).mean()
    return 1 - dice_loss
