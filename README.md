# Tomato Leaf Disease Classification

This project classifies tomato leaf images into 10 categories from the PlantVillage dataset using traditional machine learning.

Instead of training a deep learning model, the pipeline extracts image features using HOG, LBP, and color histograms, then trains and compares four classifiers:

* Support Vector Machine
* Random Forest
* K-Nearest Neighbors
* Logistic Regression

Model runs and parameter tuning results are tracked with Weights & Biases.

## Dataset

This project uses the tomato subset of the PlantVillage dataset.

You can download it from:

* Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
* Original GitHub repository: https://github.com/spMohanty/PlantVillage-Dataset

After downloading and extracting the dataset, arrange the folders like this:

```text
data/PlantVillage/
    Tomato___Bacterial_spot/
    Tomato___Early_blight/
    Tomato___Late_blight/
    Tomato___Leaf_Mold/
    Tomato___Septoria_leaf_spot/
    Tomato___Spider_mites Two-spotted_spider_mite/
    Tomato___Target_Spot/
    Tomato___Tomato_Yellow_Leaf_Curl_Virus/
    Tomato___Tomato_mosaic_virus/
    Tomato___healthy/
```

The dataset path can be changed through `data_dir` in `config.py`.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Weights & Biases Setup

Create a `.env` file in the project root:

```env
WANDB_API_KEY=<your api key from https://wandb.ai/authorize>
WANDB_ENTITY=<your WandB username or team>
WANDB_PROJECT=plant-disease-detection
WANDB_MODE=online
```

Set `WANDB_MODE=disabled` if you want to run the project without logging to WandB.

## Running the Pipeline

Run the full experiment with:

```bash
python main.py
```

The pipeline will:

1. Load and summarize the dataset
2. Extract HOG, LBP, and color histogram features
3. Compare SVM, Random Forest, KNN, and Logistic Regression
4. Run feature ablation experiments
5. Tune the SVM `C` and `gamma` parameters
6. Evaluate the final model on the test set
7. Save the results and confusion matrix

Generated files are stored in the `results/` directory:

```text
results/
    results.json
    results.md
    confusion_matrix.png
```

Feature extraction results are cached in `cache/`. After the first run, later runs can reuse the cached data instead of processing every image again.

For a faster test run, set:

```python
quick_test = True
```

in `config.py`.

## Predicting New Images

To classify images from a folder, run:

```bash
python predict.py <image_folder>
```

Example:

```bash
python predict.py demo_images
```

The script trains the selected final model using the cached features, then predicts the class of every supported image in the input folder.

If the images are stored inside folders whose names match the dataset classes, the script also reports prediction accuracy.

Example:

```text
demo_images/
    Bacterial_spot/
        image_01.jpg
    Early_blight/
        image_02.jpg
    healthy/
        image_03.jpg
```

## Project Structure

```text
config.py
main.py
predict.py

src/
    dataset.py
    features.py
    prepare.py
    train.py
    evaluate.py
```

File responsibilities:

* `config.py`: dataset paths, feature settings, model parameters, and WandB configuration
* `main.py`: runs the complete training and evaluation pipeline
* `predict.py`: predicts labels for new images
* `src/dataset.py`: loads images and creates train, validation, and test splits
* `src/features.py`: extracts HOG, LBP, and color histogram features
* `src/prepare.py`: handles loading, feature extraction, and caching
* `src/train.py`: creates and configures machine learning models
* `src/evaluate.py`: calculates metrics and generates the confusion matrix
