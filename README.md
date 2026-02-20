## 1. Problem Statement

This project implements a deep learning-based multi-label image classification system.

Each image may contain multiple attributes (Attr1–Attr4). The dataset contains 975 labelled entries, includes missing attribute values marked as NA, and some missing image files.

The objective is to train a multi-label classifier using transfer learning and provide an inference script.

---

## 2. Approach Overview

The solution uses transfer learning with a pretrained ResNet18 model trained on ImageNet.

Instead of training from scratch, the backbone layers are frozen and only the final fully connected layer is trained for the four attributes. This improves convergence and prevents overfitting given the limited dataset size.

---

## 3. Model Architecture

- Backbone: ResNet18 (ImageNet pretrained)
- Final Layer: Fully connected layer with 4 output neurons
- Output Activation: Sigmoid (for multi-label classification)
- Loss Function: BCEWithLogitsLoss
- Optimizer: Adam
- Batch Size: 16
- Epochs: 8

Multi-label classification is handled using sigmoid activation instead of softmax, since each image can have multiple attributes simultaneously.

---

## 4. Handling Missing Labels (NA)

Some attribute values in `labels.txt` are marked as NA.

To handle this:

- NA values are assigned label = 0
- A mask tensor is created
- Loss is calculated only for known labels
- NA positions are ignored during backpropagation

This ensures the model is not penalized for unknown attribute values.

---

## 5. Handling Missing Images

Some image files referenced in `labels.txt` were not present in the images folder.

To prevent runtime errors:

- Missing images are detected using file existence check
- These samples are safely skipped during training

This ensures robustness of the training pipeline.

---

## 6. Data Preprocessing and Augmentation

The following preprocessing steps are applied:

- Resize to 224x224
- Random Horizontal Flip
- Random Rotation
- Normalization using ImageNet mean and standard deviation

These augmentations help improve generalization and reduce overfitting.

---

## 7. Training Instructions

To train the model, run:

python train.py

This will:

- Load dataset
- Train the model
- Save trained weights as `model.pth`
- Generate the required loss curve `loss_plot.png`

The loss plot follows the required formatting:

- X-axis: iteration_number
- Y-axis: training_loss
- Title: Aimonk_multilabel_problem

---

## 8. Inference Instructions

To perform inference on a single image, run:

python inference.py images/image_10.jpg

Example output:

Attributes present: ['Attr1', 'Attr3']

The model uses sigmoid activation with a threshold of 0.5 to determine whether an attribute is present.

---

## 9. Folder Structure

aimonk_multilabel/
│
├── images/
├── labels.txt
├── dataset.py
├── model.py
├── train.py
├── inference.py
├── loss_plot.png
├── model.pth
├── requirements.txt
└── README.md

---

## 10. Possible Improvements

If given additional time, the following enhancements could be implemented:

- Class-wise positive weighting (pos_weight) for imbalance handling
- Focal Loss for better performance on rare attributes
- Train-validation split for performance monitoring
- Learning rate scheduling
- Threshold tuning instead of fixed 0.5
- Fine-tuning deeper layers of ResNet for improved accuracy

---

## 11. Frameworks Used

- Python
- PyTorch
- Torchvision
- Pandas
- Matplotlib
- Pillow