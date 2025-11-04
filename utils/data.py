""" Module to contain all functions related to data loading and processing """
import torch
import os
import random
import kornia.augmentation as K

from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from torchvision.transforms import ToTensor
from torchvision.transforms.functional import pil_to_tensor
import kornia.augmentation as K
import re


class CustomDataset(Dataset):
    """Dataset class to load images from folders."""

    def __init__(self, data_dir: str):
        self.root = data_dir
        self.image_path = os.path.join(self.root, r"training/images")
        self.mask_path = os.path.join(self.root, r"training/groundtruth")
        self.image_folder = sorted(os.listdir(self.image_path))
        self.mask_folder = sorted(os.listdir(self.mask_path))
        self.to_tensor = ToTensor()

    def __getitem__(self, index):
        # get filenames
        image_path = os.path.join(self.image_path, self.image_folder[index])
        mask_path = os.path.join(self.mask_path, self.mask_folder[index])

        # Load as PIL image and transform to pytorch tensor
        image = self.to_tensor(
            Image.open(image_path)
        )  # loads image in the [0, 1] range as a floating point
        mask = (
            pil_to_tensor(Image.open(mask_path)).to(torch.bool).to(torch.float32)
        )  # load binary mask as a uint

        return image, mask

    def __len__(self):
        return len(self.image_folder)


class TestingDataset(Dataset):
    """Dataset to load testing images from folder."""

    def __init__(self, data_dir: str, transform=None):
        self.root = data_dir

        # full path to testing images
        self.test_path = os.path.join(self.root, r"test_set_images")

        # this will be a list of folders called test_1 .. .test_n
        self.image_folder = sorted(os.listdir(self.test_path))

        # define to_tensor transform needed
        self.to_tensor = ToTensor()
        self.transform = transform

    def __getitem__(self, index):
        # draw image at index
        folder_name = self.image_folder[index]

        img_number = int(re.search(r"\d+", folder_name).group(0))
        # get full filename, which will be the absolute path, the folder name, and the image name (same as folder name with png ending)
        image_path = os.path.join(self.test_path, folder_name, folder_name + ".png")

        # Load as PIL image and transform to pytorch tensor
        image = self.to_tensor(
            Image.open(image_path)
        )  # loads image in the [0, 1] range as a floating point

        if self.transform:
            image = self.transform(image)

        return image, img_number

    def __len__(self):
        return len(self.image_folder)


def get_testing_loader(
    root: str,
    batch_size,
    normalize=None,
):
    # define means and stds across bands for normalization
    means = torch.tensor([0.3389, 0.3352, 0.3009])
    stds = torch.tensor([0.1965, 0.1903, 0.1907])

    if normalize:
        transforms = K.Normalize(mean=means, std=stds, keepdim=True)

    else:
        transforms = None

    dataset = TestingDataset(data_dir=root, transform=transforms)

    return DataLoader(
        dataset,
        batch_size=batch_size,
    )


class CustomDataLoader:
    """Wrapper class around regular PyTorch dataloader to be able to apply Kornia's batch transforms efficiently"""

    def __init__(
        self,
        dataset,
        transform,
        batch_size=4,
        shuffle=False,
        batch_sampler=None,
        num_workers=0,
    ):
        self.torch_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
        )
        self.batch_size = batch_size
        self.dataset = dataset
        self.transforms = transform

    def __iter__(
        self,
    ):
        # get the batches of the original loader
        for sample_batch, mask_batch in self.torch_loader:
            # apply the batch transform if option is not None
            if self.transforms is not None:
                sample_batch, mask_batch = self.transforms(sample_batch, mask_batch)

            # yield current batch to the iterator
            yield sample_batch, mask_batch  # .squeeze().type(torch.LongTensor)

    def __len__(
        self,
    ):
        return len(self.dataset)


def get_augmentations(
    cropping: bool = True,
    geometric: bool = True,
    sharpness: bool = True,
    colour: bool = True,
    rotation: bool = True,
    cropping_options: list = [0],
    geometric_options: list = [0, 1, 2],
    sharpness_options: list = [0, 1],
    colour_options: list = [0],
    rotation_options: list = [0, 1],
    batch_transforms: bool = False,
    img_size: tuple = (400, 400),
):
    """Function to fetch an augmentation pipeline with the reqeusted transforms

    It provides the following functionalities:
    high-level selection: choose to apply all geometric, sharpness, or colour transforms available
    low-level selection: choose to apply which specific transforms among all geometric transforms to apply via their list index

    If no arguments are provided, it defaults to the full pipeline.

    Args:
        cropping: whether to apply cropping transforms
        geometric: whether to apply geometric transforms
        sharpness: whether to apply any sharpness transforms
        colour: whether to apply any colour transforms
        rotation: whether to apply any rotation transforms

        cropping_options: list with indexes which of the cropping transforms to apply (see list definition below)
        geometric_options: list with indexes which of the geometric transforms to apply (see list definition below)
        sharpness_options: list with indexes which of the sharpness transforms to apply (see list definition below)
        colour_options: list with indexes which of the colour transforms to apply (see list definition below)
        rotation_options: list with indexes which of the rotation transforms to apply (see list definition below)

        batch_transforms: whether to apply the same transformation to the whole batch
        img_size: image size used in resize and random crop

    Returns:
        train_transforms: kornia augmentation pipeline to be used on training data
        test_transforms: kornia augmentaiton pipeline to be used on test and validation data
    """
    # define means and stds across bands for normalization
    means = torch.tensor([0.3389, 0.3352, 0.3009])
    stds = torch.tensor([0.1965, 0.1903, 0.1907])

    # initialise empty list of selected transforms
    selected_transforms = []

    # initialise groups of augmentation options
    cropping_transforms = [
        K.RandomResizedCrop(size=img_size, p=0.3),
    ]

    # subset list to the selected cropping transforms
    cropping_transforms = [cropping_transforms[i] for i in cropping_options]

    geometric_transforms = [
        K.RandomHorizontalFlip(p=0.5),
        K.RandomVerticalFlip(p=0.5),
        K.RandomRotation(degrees=60, p=0.5, align_corners=True),
    ]

    # subset list to the selected geometrics transforms
    geometric_transforms = [geometric_transforms[i] for i in geometric_options]

    rotation_transforms = [
        K.RandomRotation(
            degrees=torch.tensor([180.0, 180.1]), p=0.5, align_corners=True
        ),
        K.RandomRotation(degrees=torch.tensor([90.0, 90.1]), p=0.5, align_corners=True),
    ]

    rotation_transforms = [rotation_transforms[i] for i in rotation_options]

    sharpness_transforms = [
        K.RandomSharpness(
            sharpness=10,
            p=0.1,
        ),
        K.RandomBoxBlur(
            kernel_size=(5, 5), border_type="reflect", normalized=True, p=0.1
        ),
    ]
    # subset list to the selected sharpenss transforms
    sharpness_transforms = [sharpness_transforms[i] for i in sharpness_options]

    colour_transforms = [
        K.ColorJiggle(
            p=0.3,
            brightness=0.2,
            hue=0.2,
            saturation=0.2,
            contrast=0.2,
        ),
    ]

    # subset list to the selected colour transforms
    colour_transforms = [colour_transforms[i] for i in colour_options]

    # append all selected transforms to a list
    if cropping:
        selected_transforms.extend(cropping_transforms)
    if geometric:
        selected_transforms.extend(geometric_transforms)
    if rotation:
        selected_transforms.extend(rotation_transforms)
    if sharpness:
        selected_transforms.extend(sharpness_transforms)
    if colour:
        selected_transforms.extend(colour_transforms)

    train_transforms = K.container.AugmentationSequential(
        # always resize
        K.Resize(img_size),
        # add the selected transforms
        *selected_transforms,
        # always normalize at the end
        K.Normalize(mean=means, std=stds),
        # other args
        same_on_batch=batch_transforms,
        data_keys=["image", "mask"],
    )

    # always initialise the standard test pipeline
    test_transforms = K.container.AugmentationSequential(
        # only resizse and normalize on the test
        K.Resize(img_size),
        K.Normalize(mean=means, std=stds),
        # other args
        same_on_batch=batch_transforms,
        data_keys=["image", "mask"],
    )

    print("Selected augmentation pipeline: \n {}".format(train_transforms))
    return train_transforms, test_transforms


def get_dataloaders(
    root_dir: str,
    data_splits: list = [0.7, 0.1, 0.2],
    transform=True,
    batch_transforms=False,
    batch_size=16,
    concurrency=0,
    cropping: bool = False,
    geometric: bool = True,
    sharpness: bool = True,
    colour: bool = False,
    rotation: bool = False,
    cropping_options: list = [0],
    geometric_options: list = [0, 1, 2],
    sharpness_options: list = [0, 1],
    colour_options: list = [0],
    rotation_options: list = [0, 1],
    img_size: tuple = (400, 400),
):
    base_data = CustomDataset(root_dir)

    # get size of data sets and train, test, and val subsets
    data_size = len(base_data)
    train_size = int(data_splits[0] * data_size)
    val_size = int(data_splits[1] * data_size)
    test_size = data_size - train_size - val_size

    train_data, val_data, test_data = random_split(
        base_data, [train_size, val_size, test_size]
    )

    # do not pass in transforms if option is set to wrong
    if not transform:
        train_transforms, test_transforms = None, None
    
    # else, fetch requested transforms
    else: 
        train_transforms, test_transforms = get_augmentations(
            cropping,
            geometric,
            sharpness,
            colour,
            rotation,
            cropping_options,
            geometric_options,
            sharpness_options,
            colour_options,
            rotation_options,
            batch_transforms,
            img_size,
        )

    # create dataloaders with individual transforms
    training_loader = CustomDataLoader(
        train_data,
        transform=train_transforms,
        batch_size=batch_size,
        shuffle=False,
        num_workers=concurrency,
    )
    validation_loader = CustomDataLoader(
        val_data,
        transform=test_transforms,
        batch_size=batch_size,
        shuffle=False,
        num_workers=concurrency,
    )
    testing_loader = CustomDataLoader(
        test_data,
        transform=test_transforms,
        batch_size=batch_size,
        shuffle=False,
        num_workers=concurrency,
    )

    return training_loader, validation_loader, testing_loader


def resize_image(input_tensor, target_tensor):
    _, _, h, w = input_tensor.size()
    resize = K.Resize((h, w))
    return resize(target_tensor)


def reverse_normalization(
    image,
):
    reverse_transform = transforms.Compose(
        [
            transforms.Normalize(
                mean=[0.0, 0.0, 0.0], std=[1 / 0.1965, 1 / 0.1903, 1 / 0.1907]
            ),
            transforms.Normalize(mean=[-0.3389, -0.3352, -0.3009], std=[1.0, 1.0, 1.0]),
        ]
    )
    return reverse_transform(image)
