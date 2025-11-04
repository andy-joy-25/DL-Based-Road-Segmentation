# RoadMaster: Mastering Road Segmentation using Deep Neural Networks

Team **MagicaL**: Anand Choudhary, Juan Garcia Giraldo, Luca Sbicego

## Setting Up the Repository

To use the code, you'll first need to create a virtual environment to install the requirements as well as the repository. In your virtual environment, run:

```bash
conda create --name road_master python=3.9
conda activate road_master
pip install -r requirements.txt
pip install -e .
```

**Important**: Adjust the PATH_TO_DATA variable in the config/config.py file to point to the location of the data. 

## Recreating Predictions
To recreate our submission, you must first **download the RoadMaster weights** via this [Google Drive Link](https://drive.google.com/file/d/1YfzzU9hvC9GvjeqOAsCdRaGxp9LQ0DbX/view?usp=sharing) and place them in the root directory. Then, run the **run.py file** located in the root directory. This will create a folder with prediction masks in the location of your data (PATH_TO_DATA variable in the config file) and output a file `y_predicted.csv` in the working directory.  This process takes around **3-5 minutes** depending on the machine. 

In case you are interested in recreating our local performance metrics, you can download the weights created by training on our regular train-val-test split via this [Google Drive Link](https://drive.google.com/file/d/1i1kvZbjhb-ocvOpzY1PBf-Sht0WRfUgD/view?usp=sharing)

## Flowchart
![Flowchart of our end-to-end pipeline for Road Segmentation](Flowchart_MagicaL_Project2.JPG)

The flowchart of the pipeline followed by us for developing our DCNN based system can be seen above.

## File Structure:

Our results presented in the report can be logically followed by going through the notebooks in the order listed below. This way you can reproduce and understand all steps taken from initial data exploration, data augmentation tuning (Part A), individual model and loss function tuning (Part B), up to training of the final models, test-time-augmentations and model evaluation (Part C). 

We used Google Colab for all heavy computational work, by uploading the relevant scripts to the cloud and cloning into our repository via a GitHub Personal Access Token.

**Source Files:**
- **model**: Package directory for storing model implementations.
- **utils**: Package directory for utility functions and helper scripts.

**Notebooks:**
- **A. Data Exploration & Augmentation Notebooks**
  - `A1_Explore_Data.ipynb`: Notebook for data exploration and preprocessing.
  - `A2_Tune_Data_Augmentations.ipynb`: Notebook to determine the best data augmentations by tuning data augmentations on an initial DeepLabv3+ model.
- **B. Model Tuning Notebooks**
  - `B1_UNet_Training.ipynb`: Notebook for training an improved UNet model.
  - `B2_SPIN_Road_Mapper_Training.ipynb`: Notebook for training a SPIN Road Mapper model.
  - `B3_Deeplab_Training.ipynb`: Notebook for training a DeepLabv3+ model.
  - `B4_Deeplab_SPIN_Training.ipynb`: Notebook for training a custom DeepLabv3+ model with a SPIN module.
- **C. Inference Notebooks**
  - `C1_Train_Best_Model.ipynb`: Notebook to train final best model once on train-val-test data and once on full data for aicrowd subimssion.
  - `C2_Test_Time_Augmentations_Ablation.ipynb`: Notebook for comparing the effect of different Test-Time Augmentations (TTAs) on the performance of DeepLabv3+.
  - `C3_Model_Evaluation.ipynb`: Notebook for evaluating our trained DeepLabv3+ model with test-time augmentations on a local test set.

**Setup & Configuration:**
- `config/config.py`: Configuration file to change path to data.
- `requirements.txt`: File specifying the Python dependencies.
- `pyproject.toml`: Project build file.
