import os
from config import config
from utils.predict import create_submission
from models.deeplabv3plus import fetch_deeplabv3
import torch

# Reproducing submission ID: 247506
# This script runs for approximately 4 minutes on our machines.

# Set Parameters
DATA_PATH = config.PATH_TO_DATA
SUBMISSION_NAME = "y_predicted"
# the IMAGE_FOLDER folder should not exist, else the script fails as it never overwrites existing directories.
# if you want to predict mutliple files, change the name or delete the existing folder manually.
IMAGE_FOLDER_NAME = "RoadMaster_Submission" 
DEVICE= "cpu"

# Set Prediction Settings - model weights can be downloaded following the instructions in the README
MODEL_WEIGHTS = r"ROADMASTER_SUBMISSION.pth"
THRESHOLD = 0.5
PATCH_THRESHOLD = 0.25
ROTATE = False
FLIP = True
SHARPNESS = False

def main():

    # to ensure reproducibility
    torch.manual_seed(42)

    ## Define model and best weights
    model = fetch_deeplabv3(output_stride=8, num_classes=1, atrous_conv=True)
    
    # Create prediction mask along with final submission
    create_submission(
                model=model,
                weight_path=MODEL_WEIGHTS,
                device=DEVICE, 
                root_dir=DATA_PATH, 
                output_location=IMAGE_FOLDER_NAME,
                submission_name=SUBMISSION_NAME,
                mode="augmented", 
                aug_rotate=ROTATE, 
                aug_flip=FLIP, 
                aug_sharpness=SHARPNESS, 
                threshold=THRESHOLD, 
                patch_threshold=PATCH_THRESHOLD
                )
    
    print(
        "Predicted Masks have been saved in the following location {}. \n".format(
        os.path.join(DATA_PATH, IMAGE_FOLDER_NAME)),
        "The submission has been saved to your working directory with the name {}".format(
            SUBMISSION_NAME
        )
    )
    return


if __name__ == "__main__":
    main()