import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from utils.metrics import metrics
from utils.data import reverse_normalization


@torch.no_grad()
def test_fn(model, criterion, loader, device):
    """
    Test model.
    Args:
        model (torch.nn.Module): Model to test.
        criterion (torch.nn.Module): Loss function.
        loader (torch.utils.data.DataLoader): Testing/Validation data loader.
        device (str): Device to use.
    Returns:
        loss (float): Average loss.
        acc (float): Average accuracy.
        f1 (float): Average F1-score.
    """
    model.eval()

    # Initialize model variables
    all_predictions = []
    all_outputs = []
    all_targets = []

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        # Forward pass
        outputs = model(inputs)
        pred = (outputs.sigmoid() > 0.5).to(torch.int8)

        # Append all outputs
        all_outputs.append(outputs)
        all_predictions.append(pred)
        all_targets.append(targets)

    all_outputs = torch.cat(all_outputs, dim=0)
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Calculate loss and metrics
    loss = criterion(all_outputs, all_targets).item()
    acc, precision, recall, f1, iou, dice = metrics(all_predictions, all_targets)

    # Print metrics
    print(
        "Metrics for Loader: Average loss: {:.4f}, F1-Score: {:.4f} (Precision: {:.4f}, Recall: {:.4f}), Accuracy: {:.4f}, IOU: {:.4f}, Dice: {:.4f}".format(
            loss, f1, precision, recall, acc, iou, dice
        )
    )
    return loss, acc, f1


def run_testing(
    model,
    criterion,
    test_loader,
    device="cuda",
    test_fn=test_fn,
):
    """
    Main testing function.

    Args:
        model (torch.nn.Module): Model to train.
        test_loader (torch.utils.data.DataLoader): Testing data loader.
        criterion (torch.nn.Module): Loss function.
        device (str): Device to use.
        test_fn (function): Testing function.
    """
    model = model.to(device=device)
    model.eval()

    # Run testing
    test_loss, test_acc, test_f1 = test_fn(model, criterion, test_loader, device)

    # Print metrics
    print(f"Average Test Loss: {test_loss:.4f}")
    print(f"Average Test Accuracy: {test_acc:.4f}")
    print(f"Average Test F1-Score: {test_f1:.4f}")
    return

def show_overlay(image, mask, prediction, rescale=False):
    """
    Plot the results of a single image, mask and prediction.

    Args:
        image (torch.Tensor): Image.
        mask (torch.Tensor): Mask.
        prediction (torch.Tensor): Prediction.
        rescale (bool): Whether to rescale the images.
    """
    _, axes = plt.subplots(
        nrows=1, ncols=2, figsize=(12, 6), gridspec_kw={"width_ratios": [1, 1.25]}
    )

    # Invert normalization to get better plots
    if rescale:
        image = reverse_normalization(image)

    # Make sure dimensions are consistent
    image = torch.permute(image, (1, 2, 0)).cpu().numpy()
    mask = torch.permute(mask, (1, 2, 0)).cpu().numpy()
    prediction = torch.permute(prediction.detach(), (1, 2, 0)).cpu().numpy()

    # Display ground truth on the left subplot
    axes[0].imshow(image)
    axes[0].imshow(mask, alpha=0.5)
    axes[0].axis("off")
    axes[0].set_title("Ground Truth")

    # Display prediction heatmap on the right subplot
    axes[1].imshow(image)
    heatmap = axes[1].imshow(prediction, cmap="viridis", alpha=0.5)
    axes[1].axis("off")
    axes[1].set_title("Prediction Heatmap")

    # Add colorbar for the heatmap
    cbar = plt.colorbar(heatmap, ax=axes[1], orientation="vertical")
    cbar.set_label("Prediction Confidence")


def show_results_tensor(batch_image, batch_mask, batch_prediction, rescale=False):
    """
    Plot the results of a batch of images, masks and predictions.

    Args:
        batch_image (torch.Tensor): Batch of images.
        batch_mask (torch.Tensor): Batch of masks.
        batch_prediction (torch.Tensor): Batch of predictions.
        rescale (bool): Whether to rescale the images.
    """
    batch_size = batch_image.shape[0]

    print("Visualizing {} examples".format(batch_size))

    # Computing the probabilities of the predictions
    batch_prediction = batch_prediction.sigmoid()

    for index in range(batch_size):
        image = batch_image[[index], :, :, :].squeeze(0)
        mask = batch_mask[[index], :, :, :].squeeze(0)
        prediction = batch_prediction[[index], :, :, :].squeeze(0)

        print("Proportion of Positive Pixels predicted: ", prediction.float().mean())
        print("Proportion of Positive Pixels in Mask: ", mask.float().mean())

        show_overlay(image, mask, prediction, rescale=rescale)

        # Display the plots
        plt.show()


def compute_metrics(
    predictions,
    ground_truth,
):
    """
    Compute and print the evaluation metrics.

    Args:
        predictions (torch.tensor): tensor with all predictions.
        ground_truth (torch.tensor): tensor with all ground truths.
    Returns:
        acc (float): Average accuracy.
        f1 (float): Average F1-score.
    """

    # Calculate loss and metrics
    acc, precision, recall, f1, iou, dice = metrics(predictions, ground_truth)

    print(
        "Validation set: F1-Score: {:.4f} (Precision: {:.4f}, Recall: {:.4f}), Accuracy: {:.4f}, IOU: {:.4f}".format(
            f1, precision, recall, acc, iou
        )
    )
    return acc, f1


def plot_confusion_matrix(
    predictions,
    ground_truth,
):
    """
    Display the confusion matrices in three ways: raw prediciton count, normalized by true values, normalized by predicted values.

    Args:
        predictions (torch.tensor): tensor with all predictions.
        ground_truth (torch.tensor): tensor with all ground truths.
    """

    # convert to numpy
    y_true = ground_truth.cpu().numpy().flatten()
    y_pred = predictions.cpu().numpy().flatten()

    # plot confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(14, 8))

    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=axes[0])
    axes[0].set_title("Raw Values")
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=axes[1], normalize="true"
    )
    axes[1].set_title("Nromalized by True Values - Recall")
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=axes[2], normalize="pred"
    )
    axes[2].set_title("Nromalized by Predicted Values - Precision")

    fig.show()
    return
