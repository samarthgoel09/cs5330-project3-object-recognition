# CS 5330 - Project 3: 2D Object Recognition

**Authors:** Samarth Goel, [Partner Name]  
**Date:** February 2026

Real-time 2D object recognition system that identifies objects placed on a white surface in a translation, scale, and rotation invariant manner.

---

## Project Structure

```
cs5330-project3/
├── src/
│   ├── classifier.cpp              # Main real-time classifier (Tasks 1-6)
│   ├── evaluate.cpp                # Confusion matrix evaluation (Task 7)
│   ├── embedding_classifier.cpp    # One-shot CNN embedding classifier (Task 9)
│   ├── morphology_scratch.cpp      # From-scratch morphology demo + OpenCV comparison
│   ├── collectTraining.cpp         # Training data collection tool
│   ├── threshold.cpp               # Thresholding demo (Task 1)
│   ├── morphology.cpp              # Morphology demo (Task 2)
│   ├── segmentation.cpp            # Segmentation demo (Task 3)
│   └── features_compute.cpp        # Feature computation demo (Task 4)
├── training_data/
│   ├── features.csv                # Hand-built feature vectors
│   └── embeddings.csv              # CNN embeddings (created by embedding_classifier)
├── models/
│   └── resnet18.onnx               # ResNet18 ONNX model (download from course)
├── test_images/                    # For batch evaluation (Task 7)
│   ├── phone/
│   │   ├── phone_01.jpg
│   │   └── ...
│   ├── pen/
│   │   ├── pen_01.jpg
│   │   └── ...
│   └── [other objects]/
├── bin/                            # Compiled executables (created during build)
└── README.md
```

---

## From-Scratch Implementations

Two tasks are implemented from scratch (no OpenCV built-in functions):

1. **Thresholding** — Manual pixel-by-pixel loop for inverse binary thresholding (no `cv::threshold`)
2. **Morphological Filtering** — Custom erosion and dilation using nested pixel loops (no `cv::erode`, `cv::dilate`, or `cv::morphologyEx`)

Both are integrated into `classifier.cpp`, `evaluate.cpp`, and `embedding_classifier.cpp`.

---

## Setup & Compilation

### Prerequisites

- **OpenCV 4.12.0** (with DNN module for embedding classifier)
- **C++17** compiler (needed for `evaluate.cpp` which uses `<filesystem>`)

---

### Windows (MSVC)

1. Open **x64 Native Tools Command Prompt for VS 2022** (search in Start Menu)

2. Navigate and set up:
```cmd
cd C:\projects\cs5330-project3
set PATH=%PATH%;C:\Users\goels\Downloads\opencv\build\x64\vc16\bin
mkdir bin 2>nul
mkdir training_data 2>nul
```

3. Compile all executables:
```cmd
:: Main classifier (Tasks 1-6)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\classifier.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\classifier.exe

:: Evaluation / confusion matrix (Task 7)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" /std:c++17 src\evaluate.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\evaluate.exe

:: CNN embedding classifier (Task 9)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\embedding_classifier.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\embedding_classifier.exe

:: Morphology comparison demo (for report screenshots)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\morphology_scratch.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\morphology_scratch.exe

:: Training data collector
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\collectTraining.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\collectTraining.exe
```

---

### macOS (Homebrew + clang)

1. Install OpenCV:
```bash
brew install opencv
```

2. Navigate and set up:
```bash
cd ~/projects/cs5330-project3
mkdir -p bin training_data
```

3. Compile all executables:
```bash
# Main classifier (Tasks 1-6)
g++ -std=c++17 -o bin/classifier src/classifier.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Evaluation / confusion matrix (Task 7)
g++ -std=c++17 -o bin/evaluate src/evaluate.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# CNN embedding classifier (Task 9)
g++ -std=c++17 -o bin/embedding_classifier src/embedding_classifier.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Morphology comparison demo
g++ -std=c++17 -o bin/morphology_scratch src/morphology_scratch.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Training data collector
g++ -std=c++17 -o bin/collectTraining src/collectTraining.cpp \
    $(pkg-config --cflags --libs opencv4) -lm
```

**If `pkg-config` doesn't work**, use explicit paths:
```bash
g++ -std=c++17 -o bin/classifier src/classifier.cpp \
    -I/opt/homebrew/include/opencv4 \
    -L/opt/homebrew/lib \
    -lopencv_core -lopencv_imgproc -lopencv_highgui -lopencv_imgcodecs \
    -lopencv_videoio -lopencv_dnn -lm
```

**Note for Apple Silicon (M1/M2/M3):** Homebrew installs to `/opt/homebrew`. If on Intel Mac, replace `/opt/homebrew` with `/usr/local`.

---

### macOS — Alternative: Build with CMake

If you prefer CMake, create a `CMakeLists.txt` in the project root:

```cmake
cmake_minimum_required(VERSION 3.10)
project(ObjectRecognition)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(classifier src/classifier.cpp)
target_link_libraries(classifier ${OpenCV_LIBS})

add_executable(evaluate src/evaluate.cpp)
target_link_libraries(evaluate ${OpenCV_LIBS})

add_executable(embedding_classifier src/embedding_classifier.cpp)
target_link_libraries(embedding_classifier ${OpenCV_LIBS})

add_executable(morphology_scratch src/morphology_scratch.cpp)
target_link_libraries(morphology_scratch ${OpenCV_LIBS})

add_executable(collectTraining src/collectTraining.cpp)
target_link_libraries(collectTraining ${OpenCV_LIBS})
```

Then build:
```bash
mkdir build && cd build
cmake ..
make -j4
```

Executables will be in `build/`.

---

## Running the Programs

### 1. Collect Training Data (Task 5)

Collect feature vectors for each of your 5 objects. Run once per object:

```bash
# Windows
bin\collectTraining.exe phone
bin\collectTraining.exe pen
bin\collectTraining.exe scissors
bin\collectTraining.exe remote
bin\collectTraining.exe wallet

# macOS
./bin/collectTraining phone
./bin/collectTraining pen
./bin/collectTraining scissors
./bin/collectTraining remote
./bin/collectTraining wallet
```

**For each object:**
1. Place the object on a white surface in front of the camera
2. Adjust the threshold trackbar until the object is cleanly segmented
3. Press **SPACE** to capture a training sample
4. Rotate the object and capture 5-10 samples at different orientations
5. Press **q** when done with that object

Training data is saved to `training_data/features.csv`.

---

### 2. Run the Main Classifier (Task 6)

```bash
# Windows
bin\classifier.exe training_data\features.csv

# macOS
./bin/classifier training_data/features.csv
```

**Controls:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `d` | Toggle dynamic threshold |
| `n` | Add new training sample (prompts for label) |
| `s` | Save screenshot (output, thresholded, cleaned) |
| `+`/`-` | Adjust unknown object threshold |
| Trackbar | Adjust threshold manually |

**What to verify:**
- Green dot at centroid, blue oriented bounding box, red orientation axis
- Yellow label text showing predicted class and distance
- Label should stay consistent as you rotate/move the object
- Unknown objects should show "unknown" when distance exceeds threshold

---

### 3. Evaluate Performance / Confusion Matrix (Task 7)

**Option A — Batch mode** (recommended for report):

First, create a `test_images/` directory with subdirectories for each class containing 3+ test images:
```
test_images/
  phone/    → phone_01.jpg, phone_02.jpg, phone_03.jpg
  pen/      → pen_01.jpg, pen_02.jpg, pen_03.jpg
  scissors/ → scissors_01.jpg, scissors_02.jpg, scissors_03.jpg
  remote/   → remote_01.jpg, remote_02.jpg, remote_03.jpg
  wallet/   → wallet_01.jpg, wallet_02.jpg, wallet_03.jpg
```

Then run:
```bash
# Windows
bin\evaluate.exe training_data\features.csv test_images

# macOS
./bin/evaluate training_data/features.csv test_images
```

**Option B — Interactive mode** (if no pre-captured test images):
```bash
# Windows
bin\evaluate.exe training_data\features.csv

# macOS
./bin/evaluate training_data/features.csv
```
- Press **SPACE** to classify the current object
- Type the **true label** when prompted
- Press **r** to view the confusion matrix so far
- Press **q** to finish and print final results

**Output:** Prints confusion matrix to console and saves `confusion_matrix.csv`.

**What to verify:**
- Each object classified at 3+ different positions/orientations
- Confusion matrix shows true labels (rows) vs predicted labels (columns)
- Overall accuracy printed at the bottom
- `confusion_matrix.csv` is generated for the report

---

### 4. CNN Embedding Classifier (Task 9)

```bash
# Windows
bin\embedding_classifier.exe models\resnet18.onnx training_data\embeddings.csv training_data\features.csv

# macOS
./bin/embedding_classifier models/resnet18.onnx training_data/embeddings.csv training_data/features.csv
```

**First run workflow (building the embedding DB):**
1. Place an object in view
2. Press **n** → type the label → embedding is saved (one-shot!)
3. Repeat for each of your 5 objects (only 1 sample needed per class)
4. After adding all objects, it classifies in real time

**Controls:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `n` | Add one-shot embedding sample (prompts for label) |
| `c` | Toggle comparison mode (CNN vs hand-built features) |
| `v` | Toggle ROI preview window |
| `s` | Save screenshot + ROI image |

**What to verify:**
- Press `v` to see the ROI being fed to ResNet18 (should show the aligned, cropped object)
- Press `c` to see both `[CNN]` and `[HBF]` labels — compare which is correct more often
- CNN should work with just 1 training sample per class (one-shot)
- Hand-built features need 5-10 samples per class for good performance

---

### 5. Morphology Comparison Demo (for report)

```bash
# Windows
bin\morphology_scratch.exe

# macOS
./bin/morphology_scratch
```

Shows 4 windows side-by-side: Original, Thresholded, Cleaned (from scratch), Cleaned (OpenCV).

**What to verify:**
- "Cleaned (from scratch)" and "Cleaned (OpenCV)" should look identical
- Press **s** to save comparison frames for the report
- Adjust kernel size trackbar to see the effect of different structuring element sizes

---

## Troubleshooting

### Camera not opening
- Check camera index: change `cv::VideoCapture(0)` to `cv::VideoCapture(1)` if you have multiple cameras
- On macOS, grant camera permission when prompted

### "Cannot open training file"
- Make sure `training_data/` directory exists
- Check the path matches your working directory

### evaluate.cpp won't compile
- Needs C++17 for `<filesystem>`: use `/std:c++17` on Windows or `-std=c++17` on macOS

### ResNet18 layer name error
- If you get an error about `"onnx_node!resnetv22_flatten0_reshape0"`, your ONNX model may use different layer names
- Check available layers by adding: `for (auto &n : net.getLayerNames()) std::cout << n << std::endl;`

### macOS: opencv4 not found by pkg-config
```bash
export PKG_CONFIG_PATH="/opt/homebrew/lib/pkgconfig:$PKG_CONFIG_PATH"
```

### Objects not detected
- Adjust threshold trackbar — objects should appear white in the binary image
- Make sure objects are darker than the background
- Increase lighting to make background more uniform

---

## Report Checklist

| Task | What to include | Source |
|------|-----------------|--------|
| 1. Threshold | 2-3 thresholded images | `classifier.exe` → press `s` |
| 2. Morphology | 2-3 cleaned images (same objects as Task 1) | `classifier.exe` → press `s` |
| 3. Segmentation | 2-3 colored region maps | `segmentation.exe` or `features_compute.exe` → press `s` |
| 4. Features | 2-3 images with axis + bounding box, feature vectors | `classifier.exe` → press `s`, console output |
| 5. Training | Explain training workflow | Describe `collectTraining` or `n` key in classifier |
| 6. Classification | Result image for each object category with label | `classifier.exe` → press `s` for each object |
| 7. Evaluation | 5×5 confusion matrix | `evaluate.exe` → `confusion_matrix.csv` |
| 8. Demo | Video link of system running | Screen record `classifier.exe` in action |
| 9. Embedding | CNN vs hand-built comparison, explain embedding method | `embedding_classifier.exe` with `c` toggle |
