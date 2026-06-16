# Sign Language Detection for English Alphabets (A–J)

A real-time sign language detection system that recognizes English alphabets **A to J** using **Faster R-CNN** with a **MobileNetV3 Large FPN** backbone. The project combines a custom annotated dataset with the public ASL Alphabet dataset and provides live detection through a FastAPI web application. 

## Features

* Real-time hand sign detection using webcam input
* Detection and classification of English alphabets **A–J**
* Bounding box visualization with confidence scores
* Word-building functionality from detected signs
* Detection history with timestamps
* REST API endpoint for image-based predictions
* Lightweight backbone optimized for faster inference
* Feature map visualization for model interpretability

## Demo

The application supports:

* Live camera feed processing
* Automatic sign recognition every second
* Annotated output with labels and confidence scores
* JSON-based prediction API

## Model Architecture

This project uses **Faster R-CNN**, a two-stage object detection framework:

1. **Region Proposal Network (RPN)** generates candidate object regions.
2. **ROI Head** classifies proposals and refines bounding boxes.

### Backbone

* **MobileNetV3 Large**
* **Feature Pyramid Network (FPN)**

The model was initialized with pretrained COCO weights and fine-tuned for **11 classes**:

* Background
* Alphabets A–J

MobileNetV3 Large FPN was selected for its balance between accuracy, inference speed, and model size. 

## Dataset

The training dataset combines two sources:

| Source                      | Images per Class | Total Images |
| --------------------------- | ---------------- | ------------ |
| Kaggle ASL Alphabet Dataset | 80               | 800          |
| Custom Webcam Dataset       | 10               | 100          |
| **Total**                   | **90**           | **900**      |

The custom dataset consists of personally captured images annotated using **LabelImg** in **PASCAL VOC XML** format.  

### Dataset Split

* Training: 80%
* Validation: 20%

## Data Preprocessing and Augmentation

### Preprocessing

* Resize images to **416 × 416**
* Normalize using ImageNet mean and standard deviation

### Augmentations

* Random horizontal flip (`p=0.3`)
* Random brightness and contrast (`p=0.3`)
* Hue, saturation, and value jitter (`p=0.2`)
* Gaussian noise (`p=0.1`) 

## Training Configuration

| Parameter     | Value                      |
| ------------- | -------------------------- |
| Framework     | PyTorch 2.0+               |
| Optimizer     | SGD                        |
| Learning Rate | 0.005                      |
| Momentum      | 0.9                        |
| Weight Decay  | 5e-4                       |
| Scheduler     | StepLR (step=7, gamma=0.5) |
| Epochs        | 20                         |
| Batch Size    | 4                          |
| Image Size    | 416 × 416                  |

Gradient clipping with a maximum norm of **5.0** was applied during training. 

## Project Structure

```text
project/
├── Sign_Language_FasterRCNN.ipynb
├── app.py
├── requirements.txt
├── sign_language_fasterrcnn.pth
└── dataset/
    ├── images/
    └── annotations/
```



## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/sign-language-fasterrcnn.git

cd sign-language-fasterrcnn
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Run the FastAPI Application

```bash
uvicorn app:app --reload
```

Open your browser and navigate to:

```text
http://127.0.0.1:8000
```

### API Endpoint

Send an image to the prediction endpoint:

```http
POST /predict
```

Example using cURL:

```bash
curl -X POST \
  -F "file=@sample.jpg" \
  http://127.0.0.1:8000/predict
```

The API returns:

```json
{
  "label": "A",
  "confidence": 0.97,
  "bounding_box": [x1, y1, x2, y2]
}
```

## Evaluation Metrics

The model is evaluated using:

* **mAP@0.5**
* **mAP@0.5:0.95**

A prediction is considered correct when:

* The predicted class matches the ground truth
* The Intersection over Union (IoU) exceeds the specified threshold 

## Technology Stack

* Python
* PyTorch
* TorchVision
* FastAPI
* OpenCV
* Albumentations
* LabelImg
* Uvicorn
* Google Colab
* ngrok 

## Future Improvements

* Extend support to all **26 English alphabets**
* Increase the size and diversity of the custom dataset
* Add dynamic gesture recognition for complete words and sentences
* Explore transformer-based object detectors such as **DETR**
* Deploy the application to cloud platforms for public access 

## Author

**Muhammad Moosa**
Department of Artificial Intelligence
Ghulam Ishaq Khan Institute of Engineering Sciences and Technology

## License

This project is intended for educational and research purposes. Choose an appropriate open-source license before public release.
