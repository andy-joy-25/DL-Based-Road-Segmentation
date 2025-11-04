import os
import torch
from utils.mask_to_submission import masks_to_submission
from utils.data import get_testing_loader, reverse_normalization
from torchvision.utils import save_image
import matplotlib.pyplot as plt
from utils.metrics import metrics
from torchvision.transforms.functional import rotate, adjust_sharpness, hflip, vflip
from tqdm import tqdm

@torch.no_grad()
def augmented_predictions(
    model,
    image: torch.tensor,
    rotation: bool = True,
    flips: bool = True,
    sharpness: bool = False,
) -> torch.tensor:
    """
    Function create a test-time augmented prediction for an image or batch of images.

    Args:
        model (torch.nn.Module): trained model.
        image (torch.tensor): image or batch of images for which to create augmented predictions.
        rotation (bool): whether to use rotations during predictions.
        flips (bool): whether to use flips during predictions.
        sharpness (bool): whether to use sharpness transform during predictions.

    Returns:
        mask (torch.tensor): Prediction mask of shape image with average logits across all selected augmentations.
    """

    # make sure model is in eval mode
    model.eval()
    num_augments = 0

    # get regular prediction
    masks = model(image)
    num_augments += 1

    # predict for various rotations and concatenate
    if rotation:
        for degree in [90.0, 180.0, 270.0]:
            image_ = rotate(image, angle=degree)
            augmented_mask = rotate(model(image_), angle=-degree)
            masks += augmented_mask
            num_augments += 1

    if flips:
        image_ = vflip(image)
        augmented_mask = vflip(model(image_))
        masks += augmented_mask
        num_augments += 1

        image_ = hflip(image)
        augmented_mask = hflip(model(image_))
        masks += augmented_mask
        num_augments += 1

    if sharpness:
        image_ = adjust_sharpness(image, 1.5)
        augmented_mask = model(image_)
        masks += augmented_mask
        num_augments += 1

    # return average of logits
    masks /= num_augments

    return masks


@torch.no_grad()
def create_submission(
    model,
    weight_path: str,
    device: torch.device,
    root_dir: str,
    output_location: str,
    submission_name,
    mode="regular",
    aug_rotate=False,
    aug_flip=True,
    aug_sharpness=False,
    threshold=0.5,
    patch_threshold=0.25
):
    """
    Function to create the final output, i.e. the csv file required for submission along with predicted masks for inspection.

    Args:
        model (torch.nn.Module): model class.
        weight_path (str): relative or absolute path to model weights.
        device (torch.device): device (one of cuda or cpu).
        root_dir (str): path to selected output location.
        output_location (str): folder name that will be created to store mask and csv output.
        submission_name (str): name of the csv file to be created; can be set to None if no output is desired.
        mode (str): mode to determine if test-time augmentations are used (one of regular or augmented)
        aug_rotate (bool): whether to use rotations during predictions.
        aug_flip (bool): whether to use flips during predictions.
        aug_sharpness (bool): whether to use sharpness transform during predictions.
        threshold (float): threshold for binary classification of predictions.
        patch_threshold (float): threshold for assinging positive label to image patch.
    Returns:
        None
    """
    prediction_names = []
    output_path = os.path.join(root_dir, output_location)

    if not os.path.exists(output_location):
        os.makedirs(output_path)
    else:
        raise ValueError(
            "Predictions already seem to exist at this location. Please delete the folder manually or choose a new location."
        )

    # load model checkpoint, map weights from cuda to cpu if needed

    model.load_state_dict(torch.load(weight_path, map_location=torch.device("cpu")))

    # set model to eval
    model = model.to(device=device)
    model.eval()

    # get testing loader
    loader = get_testing_loader(root_dir, batch_size=1, normalize=True)

    # predict for image batch
    for image, number in tqdm(loader, total=len(loader.dataset)):
        image = image.to(device)

        number = number.item()
        if mode == "regular":
            prediction = model(image)
        if mode == "augmented":
            prediction = augmented_predictions(
                model, image, aug_rotate, aug_flip, aug_sharpness
            )

        mask = (prediction.sigmoid() > threshold).to(torch.float32)

        # save to disk
        image_name = os.path.join(output_path, "mask_{}.png".format(number))
        save_image(mask, image_name)

        # append saved image name
        prediction_names.append(image_name)

    print("Sucessfully saved predictions.".format(number))

    if submission_name:
        print("Print now creating submission.csv...")
        submission_file = os.path.join(submission_name + ".csv")
        masks_to_submission(submission_file, patch_threshold, *prediction_names)
        print("Succesfully saved .csv submission file to {}".format(submission_file))

    return


@torch.no_grad()
def performance_metrics(
    model,
    mode: str,
    device,
    loader,
    criterion,
    aug_rotate=True,
    aug_flip=True,
    aug_sharpness=False,
    threshold: float = 0.5,
):
    """Function to calculate performance metrics on images in a dataloader, providing functionalities for test-time-augmentations.
    Args:
        model (torch.nn.Module): trained model.
        mode (str): mode to determine if test-time augmentations are used (one of regular or augmented)
        device (str): deivce (one of cuda or cpu).
        criterion (): loss function returning loss of samples.
        aug_rotate (bool): whether to use rotations during predictions.
        aug_flips (bool): whether to use flips during predictions.
        aug_sharpness (bool): whether to use sharpness transform during predictions.
        threshold (bool): threshold for binary predictions

    Returns:
        loss (float): Average loss.
        acc (float): accuracy.
        f1 (float): F1-score.
    """
    model.eval()

    # Initialize model variables
    all_predictions = []
    all_outputs = []
    all_targets = []

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        if mode == "regular":
            outputs = model(inputs)

        if mode == "augmented":
            outputs = augmented_predictions(
                model, inputs, aug_rotate, aug_flip, aug_sharpness
            )

        pred = (outputs.sigmoid() > threshold).to(torch.int8)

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

    print(
        "Validation set: Average loss: {:.4f}, F1-Score: {:.4f} (Precision: {:.4f}, Recall: {:.4f}), Accuracy: {:.4f}, IOU: {:.4f}".format(
            loss, f1, precision, recall, acc, iou
        )
    )

    return loss, acc, f1


def load_checkpoint(model, device, path: str):
    """
    Function to load model weights and map it from cuda to cpu if needed.

    Args:
        model (torch.nn.Module): Model to map weights to.
        device (str): deivce (one of cuda or cpu).
        path (str): relative or absolute path to model weights.
    Returns:
        model (torch.nn.Module): Model with loaded weights.
    """

    if device == "cpu":
        model.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
    else:
        model.load_state_dict(torch.load(path))
    model.eval()
    return model


@torch.no_grad()
def get_all_predictions(
    model,
    mode: str,
    device,
    loader,
    aug_rotate=True,
    aug_flip=True,
    aug_sharpness=False,
):
    """Function to calculate performance metrics on images in a dataloader, providing functionalities for test-time-augmentations.
    Args:
        model (torch.nn.Module): trained model.
        mode (str): mode to determine if test-time augmentations are used (one of regular or augmented)
        device (str): deivce (one of cuda or cpu).
        loader (torch.dataloader): dataloader object for which to create predictions.
        aug_rotate (bool): whether to use rotations during predictions.
        aug_flips (bool): whether to use flips during predictions.
        aug_sharpness (bool): whether to use sharpness transform during predictions.

    Returns:
        all_outputs (torch.tensor): predicted logits.
        all_targets (torch.tensor): ground truth labels.
    """
    model.eval()

    # Initialize model variables
    all_outputs = []
    all_targets = []

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        if mode == "regular":
            outputs = model(inputs)

        if mode == "augmented":
            outputs = augmented_predictions(
                model, inputs, aug_rotate, aug_flip, aug_sharpness
            )

        # Append all outputs
        all_outputs.append(outputs)
        all_targets.append(targets)

    all_outputs = torch.cat(all_outputs, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    return all_outputs, all_targets


def patch_predictions(all_outputs, all_targets, threshold=0.5, patch_threshold=0.25):
    """Function to convert pixel-wise prediction to prediction in patches.
    Args:
        all_outputs (torch.tensor): predicted logits.
        all_targets (torch.tensor): ground truth labels.
        threshold (float): threshold for assigning label to pixel via the sigmoid function.
        patch_threshold (float): threshold for assigning labels to patches.

    Returns:
        patch_predictions (torch.tensor): tensor with all patch predictions.
        patch_gt (torch.tensor): tensor with all patch ground truths.
    """

    patch_predictions = []
    patch_gt = []

    for b in range(all_outputs.shape[0]):
        image = all_outputs[b, 0, :, :]
        prediction = (image.sigmoid() > threshold).to(torch.uint8)
        gt = all_targets[b, 0, :, :]

        patched_image = image_to_patches(prediction, patch_threshold=patch_threshold)
        patched_gt = image_to_patches(gt, patch_threshold=patch_threshold)

        patch_predictions.append(patched_image)
        patch_gt.append(patched_gt)

    patch_predictions = torch.cat(patch_predictions, dim=0)
    patch_gt = torch.cat(patch_gt, dim=0)

    return patch_predictions, patch_gt


def patch_to_label(patch, patch_threshold=0.25):
    """Function to assign a label to an image patch.
    Args:
        patch (torch.tensor): image patch.
        patch_threshold (float): threshold for assigning label.

    Returns:
        label (int): integer representing class label for given patch.
    """
    df = torch.mean(patch.float()).item()
    if df > patch_threshold:
        return 1
    else:
        return 0


def image_to_patches(im, patch_threshold):
    """Function to assign a patched labels to a given image.
    Args:
        im (torch.tensor): single image.
        patch_threshold (float): threshold for assigning label.

    Returns:
        labels (torch.tensor): flat tensor of all image labels.
    """
    labels = []
    patch_size = 16
    for j in range(0, im.shape[1], patch_size):
        for i in range(0, im.shape[0], patch_size):
            patch = im[i : i + patch_size, j : j + patch_size]
            label = patch_to_label(patch, patch_threshold)
            labels.append(label)
    return torch.tensor(labels)
