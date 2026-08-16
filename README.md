# CS 5330 - Project 3: 2D Object Recognition

**Authors:** Samarth Goel, Eugenie Mangon  
**Date:** February 2026

Real-time 2D object recognition system that identifies objects placed on a white surface in a translation, scale, and rotation invariant manner.

**No time travel days were used for this project.**

---

## Project Structure
```
cs5330-project3/
├── src/
│   ├── classifier.cpp              # Main classifier with selectable distance metrics
│   ├── evaluate.cpp                # Confusion matrix evaluation (Task 7)
│   ├── embedding_classifier.cpp    # One-shot CNN embedding classifier (Task 9)
│   ├── morphology_scratch.cpp      # From-scratch morphology demo + OpenCV comparison
│   ├── collectTraining.cpp         # Training data collection from still images (Task 5)
│   ├── threshold.cpp               # Standalone thresholding demo with trackbar (Task 1)
│   ├── morphology.cpp              # Standalone morphology demo (Task 2)
│   ├── segmentation.cpp            # Standalone segmentation demo (Task 3)
│   ├── features_compute.cpp        # Standalone feature computation demo (Task 4)
│   ├── utilities.cpp               # Professor's embedding utility functions
├── include/
│   └── features.h                  # Feature function declarations
├── training_data/
│   ├── features.csv                # Hand-built feature vectors (37 samples, 10 classes)
│   └── embeddings.csv              # CNN embeddings (created by embedding_classifier)
├── test_images/                    # For batch evaluation (Task 7)
│   ├── phone/
│   ├── remote/
│   ├── glasses/
│   ├── mouse/
│   ├── hairtie/
│   ├── wallet/
│   ├── keys/
│   ├── sunglasses/
│   ├── charger/
│   └── scissors/
├── plot_embeddings.py              # Python script for 2D PCA embedding plot (Extension 4)
├── resnet18-v2-7.onnx              # ResNet18 ONNX model — NOT in this repo, see Prerequisites
├── bin/                            # Compiled executables (created during build)
├── Makefile                        # macOS build file
└── README.md
```

---

## Important Note: Still Images Instead of Live Camera

Due to MacBook built-in camera limitations, all programs were modified to process **still images** passed as command line arguments rather than capturing live video. The pipeline is identical — thresholding, morphological cleanup, segmentation, feature extraction, and classification all run the same way, just on a provided image file instead of a camera frame. Each program saves output images automatically with descriptive filenames.

---

## From-Scratch Implementations

Two tasks are implemented from scratch (no OpenCV built-in functions), satisfying the pair requirement:

1. **Thresholding (Task 1)** — Manual pixel-by-pixel loop for inverse binary thresholding. Does NOT use `cv::threshold`.
2. **Morphological Filtering (Task 2)** — Custom erosion and dilation using nested pixel loops with a rectangular structuring element. Does NOT use `cv::erode`, `cv::dilate`, or `cv::morphologyEx`.

Both are integrated into `classifier.cpp`, `evaluate.cpp`, and `embedding_classifier.cpp`.

---

## Setup & Compilation

### Prerequisites

- **OpenCV 4.x** installed via Homebrew (includes DNN module for Task 9)
- **clang++ with C++17** support
- **ResNet18 ONNX model** — `resnet18-v2-7.onnx`, placed in the project root.
  **This file is not in the repository.** It is a 44 MB pretrained model from the ONNX
  model zoo, not part of this project's work, so it is not committed here. It was
  provided with the CS 5330 course materials and is also available from the
  [ONNX model zoo](https://github.com/onnx/models). Only Task 9 (the CNN embedding
  classifier) needs it; every other task runs without it. The path is passed on the
  command line, so it can live anywhere.

---

### Windows (MSVC) — Samarth's Build

1. Open **x64 Native Tools Command Prompt for VS 2022**

2. Navigate and set up:
```cmd
cd C:\projects\cs5330-project3
set PATH=%PATH%;C:\Users\goels\Downloads\opencv\build\x64\vc16\bin
mkdir bin 2>nul
mkdir training_data 2>nul
```

3. Compile all executables:
```cmd
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\classifier.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\classifier.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\threshold.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\threshold.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\morphology.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\morphology.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\segmentation.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\segmentation.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\features_compute.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\features_compute.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\collectTraining.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\collectTraining.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" /std:c++17 src\evaluate.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\evaluate.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\embedding_classifier.cpp src\utilities.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\embedding_classifier.exe
```

---

### macOS (Eugenie's Build — Makefile)

Install OpenCV via Homebrew:
```bash
brew install opencv
```

Build all executables at once:
```bash
make
```

Clean and rebuild:
```bash
make clean && make
```

The Makefile uses `clang++` with C++17, links against OpenCV at `/opt/homebrew`, and includes the DNN module for the embedding classifier. The `embedding_classifier` target links both `embedding_classifier.o` and `utilities.o` together.

---

## Tasks Summary

| Task | Description | Key File |
|------|-------------|----------|
| Task 1 | Threshold input image — from scratch pixel loop | `threshold.cpp` |
| Task 2 | Morphological cleanup — from scratch erosion/dilation | `morphology_scratch.cpp` |
| Task 3 | Segment image into colored regions | `segmentation.cpp` |
| Task 4 | Compute features — oriented bounding box, Hu moments, percent filled | `features_compute.cpp` |
| Task 5 | Collect training data from still images into CSV | `collectTraining.cpp` |
| Task 6 | Classify images using nearest neighbor with scaled Euclidean distance | `classifier.cpp` |
| Task 7 | Evaluate performance with 10x10 confusion matrix | `evaluate.cpp` |
| Task 8 | Demo video of system classifying all 10 objects | screen recording |
| Task 9 | One-shot classification using ResNet18 CNN embeddings | `embedding_classifier.cpp` |

---

## Extensions Summary

| Extension | Description | Key File |
|-----------|-------------|----------|
| Extension 1 | Manhattan distance metric as alternative to Euclidean | `classifier.cpp` |
| Extension 2 | Cosine similarity distance metric | `classifier.cpp` |
| Extension 3 | 5 additional objects added to DB (wallet, keys, sunglasses, charger, scissors) | `collectTraining.cpp` |
| Extension 4 | 2D PCA plot of ResNet18 embeddings showing class separation | `plot_embeddings.py` |
| Extension 5 | Live bar chart showing classification confidence across all classes | `classifier.cpp` |
| Extension 6 | Unknown object detection using distance threshold | `classifier.cpp` |

---

## Key Commands

### Tasks 1-4: Individual pipeline demos
```bash
./bin/threshold phone.png
./bin/morphology_scratch phone.png
./bin/segmentation phone.png
./bin/features_compute phone.png
```

### Task 5: Collect training data
```bash
./bin/collectTraining phone phone.png phone2.png phone3.png
./bin/collectTraining remote remote.png remote2.png remote3.png
./bin/collectTraining glasses glasses.png glasses2.png glasses3.png
./bin/collectTraining mouse mouse.png mouse2.png mouse3.png
./bin/collectTraining hairtie hairtie.png hairtie2.png hairtie3.png
```

### Task 6: Classify images
```bash
# Default Euclidean distance
./bin/classifier phone.png

# Alternative metrics (Extensions 1 & 2)
./bin/classifier phone.png manhattan
./bin/classifier phone.png cosine
```

### Task 7: Evaluate with confusion matrix
```bash
./bin/evaluate training_data/features.csv test_images
```

### Task 9: One-shot embedding classifier
```bash
# Train embeddings
./bin/embedding_classifier resnet18-v2-7.onnx phone.png training_data/embeddings.csv training_data/features.csv -train

# Classify
./bin/embedding_classifier resnet18-v2-7.onnx test_images/phone/testphone.png training_data/embeddings.csv training_data/features.csv
```

### Extension 3: Add new objects
```bash
./bin/collectTraining wallet wallet.png wallet2.png wallet3.png
./bin/collectTraining keys key.png key2.png key3.png
./bin/collectTraining sunglasses sunglasses.png sunglasses2.png sunglasses3.png
./bin/collectTraining charger charger.png charger2.png charger3.png
./bin/collectTraining scissors scissors.png scissors2.png scissors3.png
```

### Extension 4: 2D embedding plot
```bash
python3 -m venv venv
source venv/bin/activate
pip install scikit-learn matplotlib numpy
python3 plot_embeddings.py
```

### Extension 6: Unknown object detection
```bash
./bin/classifier hairbrush.png
./bin/classifier hairclip.png
```

---

## Troubleshooting


### Objects not detected
- Use `./bin/threshold <image>` with the trackbar to find the right threshold value
- Make sure objects are darker than the background
- Dynamic threshold is computed as 80% of the image mean

---
