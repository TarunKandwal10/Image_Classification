# Assignment 9: Image Classification using CNN

## Objective

An animal welfare organization wants to automate the classification of pet images into **Cats** and **Dogs**. This project develops a Convolutional Neural Network (CNN) model to classify images accurately.

## Dataset

- **Dataset:** Cats vs Dogs Dataset
- **Source:** [Kaggle - Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
- **Classes:** 2 (Cat, Dog)

> **Note:** The dataset is not included in this repository. Please download it from the Kaggle link above and place it in a folder named `dataset` in the project root directory.

## Libraries Used

| Library | Purpose |
|---------|---------|
| TensorFlow / Keras | Building and training the CNN model |
| NumPy | Numerical computations |
| Matplotlib | Plotting graphs and displaying images |
| Seaborn | Plotting confusion matrix heatmap |
| Pillow (PIL) | Loading and handling images |
| scikit-learn | Evaluation metrics (precision, recall, F1-score, confusion matrix) |

## Methodology

1. **Data Understanding** – Loaded the dataset, explored folder structure, displayed sample images, and identified dataset properties (number of classes, image dimensions, total images).

2. **Data Preprocessing** – Resized all images to 128×128 pixels, normalized pixel values to range 0–1, split data into 80% training and 20% testing, and created data generators using Keras.

3. **Model Development** – Built a CNN model with the specified architecture, compiled it with Adam optimizer and binary crossentropy loss, and trained for 10 epochs.

4. **Model Evaluation** – Evaluated the model using test accuracy, precision, recall, F1-score. Generated confusion matrix and training graphs.

5. **Conclusion** – Summarized key findings and discussed advantages and limitations of CNN.

## CNN Architecture

```
Layer                          Output Shape         Parameters
─────────────────────────────────────────────────────────────
Conv2D (32 filters, 3×3)       (126, 126, 32)       896
MaxPooling2D (2×2)             (63, 63, 32)         0
Conv2D (64 filters, 3×3)       (61, 61, 64)         18,496
MaxPooling2D (2×2)             (30, 30, 64)         0
Conv2D (128 filters, 3×3)      (28, 28, 128)        73,856
MaxPooling2D (2×2)             (14, 14, 128)        0
Flatten                        (25088)              0
Dense (128 neurons, ReLU)      (128)                3,211,392
Dense (1 neuron, Sigmoid)      (1)                  129
─────────────────────────────────────────────────────────────
Total Parameters: ~3,304,769
```

## Results

- The model was trained for 10 epochs on the Cats vs Dogs dataset.
- Achieved reasonable accuracy in classifying cat and dog images.
- Training and validation accuracy/loss graphs show the model's learning progress.
- Confusion matrix shows the distribution of correct and incorrect predictions.

### Output Files Generated
- `sample_images.png` – 5 sample images from the dataset
- `confusion_matrix.png` – Confusion matrix heatmap
- `accuracy_vs_epoch.png` – Training vs Validation accuracy graph
- `loss_vs_epoch.png` – Training vs Validation loss graph
- `cats_dogs_cnn_model.h5` – Saved trained model

## How to Run

### Option 1: Run Locally

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd Image-Classification
   ```

2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle and extract it into a `dataset` folder in the project root.

4. Run the script:
   ```bash
   python Assignment-9.py
   ```

### Option 2: Run with Docker

1. Build the Docker image:
   ```bash
   docker build -t image-classification .
   ```

2. Run the container:
   ```bash
   docker run -v $(pwd)/dataset:/app/dataset image-classification
   ```

## Conclusion

The CNN model successfully classifies cat and dog images with good accuracy. Convolution layers extract spatial features like edges and textures, while pooling layers reduce dimensions and computational cost. CNN has a clear advantage over ANN for image classification because it preserves spatial relationships between pixels. However, CNN requires large labeled datasets and significant computational resources for training.

## Author
- Name: Tarun Kandwal
- Reg. No.: 23BCE11789
- Application No.: IN26010732
- Batch No.: 2B
