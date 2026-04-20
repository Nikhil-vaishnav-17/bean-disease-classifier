# Bean Leaf Disease Classifier

## What does this project do?
This project takes a bean leaf image as input and classifies it into one of three categories: **angular leaf spot**, **bean rust**, or **healthy**. A live demo allows anyone to upload an image or select a sample and get an instant prediction with confidence scores.

## Dataset
We used the [Beans dataset](https://huggingface.co/datasets/beans) from HuggingFace Datasets.

| Split      | Images |
|------------|--------|
| Train      | 1034   |
| Validation | 133    |
| Test       | 128    |

Classes are evenly distributed (~345 images per class in training), so no class imbalance handling was needed.

## Model
We used **EfficientNet-B0** pretrained on ImageNet (1.2 million images). Instead of training from scratch, we applied transfer learning in two phases:

1. **Phase 1 — Frozen layers:** Froze all early layers and trained only the classifier head for 5 epochs. This taught the model which pre-learned features map to our 3 classes without disturbing the pretrained weights.
2. **Phase 2 — Fine-tuning:** Unfroze all layers and trained the full network at a lower learning rate (1e-4) for 5 more epochs, allowing small adjustments to better suit our plant disease images.

## Results

| Metric        | Score |
|---------------|-------|
| Test Accuracy | 84%   |
| Val Accuracy  | 88%   |

**Per-class performance (test set):**

| Class              | Precision | Recall | F1  |
|--------------------|-----------|--------|-----|
| angular_leaf_spot  | 0.84      | 0.84   | 0.84|
| bean_rust          | 0.85      | 0.77   | 0.80|
| healthy            | 0.85      | 0.93   | 0.89|

The model struggles most with **bean_rust** recall (0.77) — it misclassifies some rust cases as angular leaf spot, likely due to visual similarity between the two diseases.

## How to Run

```bash
# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv sync

# Run the demo
python app.py
```

Then open `http://127.0.0.1:7860` in your browser. Use the example buttons to test without uploading an image.

## Tech Stack
- Python 3.10
- PyTorch + torchvision
- timm (EfficientNet-B0)
- HuggingFace Datasets
- Gradio
- scikit-learn