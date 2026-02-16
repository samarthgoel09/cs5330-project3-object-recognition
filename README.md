# CS 5330 - Project 3: 2D Object Recognition

**Authors:** Samarth Goel, [Partner Name]  
**Date:** February 2026

Real-time 2D object recognition system that identifies objects placed on a white surface in a translation, scale, and rotation invariant manner.

---

## Project Structure

```
cs5330-project3/
├── src/
│   ├── classifier.cpp              # Main real-time classifier (Tasks 1-6 integrated)
│   ├── evaluate.cpp                # Confusion matrix evaluation (Task 7)
│   ├── embedding_classifier.cpp    # One-shot CNN embedding classifier (Task 9)
│   ├── morphology_scratch.cpp      # From-scratch morphology demo + OpenCV comparison
│   ├── collectTraining.cpp         # Training data collection tool (Task 5)
│   ├── threshold.cpp               # Standalone thresholding demo (Task 1)
│   ├── morphology.cpp              # Standalone morphology demo (Task 2)
│   ├── segmentation.cpp            # Standalone segmentation demo (Task 3)
│   └── features_compute.cpp        # Standalone feature computation demo (Task 4)
├── training_data/
│   ├── features.csv                # Hand-built feature vectors
│   └── embeddings.csv              # CNN embeddings (created by embedding_classifier)
├── models/
│   └── resnet18.onnx               # ResNet18 ONNX model (download from course)
├── test_images/                    # For batch evaluation (Task 7)
│   ├── phone/
│   │   ├── phone_01.jpg ...
│   ├── pen/
│   │   ├── pen_01.jpg ...
│   └── [other objects]/
├── bin/                            # Compiled executables (created during build)
└── README.md
```

---

## From-Scratch Implementations

Two tasks are implemented from scratch (no OpenCV built-in functions), satisfying the pair requirement:

1. **Thresholding (Task 1)** — Manual pixel-by-pixel loop for inverse binary thresholding. Does NOT use `cv::threshold`.
2. **Morphological Filtering (Task 2)** — Custom erosion and dilation using nested pixel loops with a rectangular structuring element. Does NOT use `cv::erode`, `cv::dilate`, or `cv::morphologyEx`.

Both are integrated into `classifier.cpp`, `evaluate.cpp`, and `embedding_classifier.cpp`.

---

## Setup & Compilation

### Prerequisites

- **OpenCV 4.12.0** (with DNN module for Task 9 embedding classifier)
- **C++17** compiler (needed for `evaluate.cpp` which uses `<filesystem>`)
- **ResNet18 ONNX model** — download from course website and place in `models/resnet18.onnx`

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
:: Main classifier (Tasks 1-6 integrated)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\classifier.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\classifier.exe

:: Standalone demos for individual tasks (Tasks 1-4)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\threshold.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\threshold.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\morphology.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\morphology.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\segmentation.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\segmentation.exe

cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\features_compute.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\features_compute.exe

:: Training data collector (Task 5)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\collectTraining.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\collectTraining.exe

:: Evaluation / confusion matrix (Task 7)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" /std:c++17 src\evaluate.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\evaluate.exe

:: CNN embedding classifier (Task 9)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\embedding_classifier.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\embedding_classifier.exe

:: Morphology from-scratch comparison demo (for report screenshots)
cl /EHsc /I"C:\Users\goels\Downloads\opencv\build\include" src\morphology_scratch.cpp /link /LIBPATH:"C:\Users\goels\Downloads\opencv\build\x64\vc16\lib" opencv_world4120.lib /OUT:bin\morphology_scratch.exe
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
# Main classifier (Tasks 1-6 integrated)
g++ -std=c++17 -o bin/classifier src/classifier.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Standalone demos for individual tasks (Tasks 1-4)
g++ -std=c++17 -o bin/threshold src/threshold.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

g++ -std=c++17 -o bin/morphology src/morphology.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

g++ -std=c++17 -o bin/segmentation src/segmentation.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

g++ -std=c++17 -o bin/features_compute src/features_compute.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Training data collector (Task 5)
g++ -std=c++17 -o bin/collectTraining src/collectTraining.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Evaluation / confusion matrix (Task 7)
g++ -std=c++17 -o bin/evaluate src/evaluate.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# CNN embedding classifier (Task 9)
g++ -std=c++17 -o bin/embedding_classifier src/embedding_classifier.cpp \
    $(pkg-config --cflags --libs opencv4) -lm

# Morphology from-scratch comparison demo
g++ -std=c++17 -o bin/morphology_scratch src/morphology_scratch.cpp \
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

**Note for Apple Silicon (M1/M2/M3):** Homebrew installs to `/opt/homebrew`. On Intel Mac, replace `/opt/homebrew` with `/usr/local`.

---

### macOS — Alternative: Build with CMake

Create a `CMakeLists.txt` in the project root:

```cmake
cmake_minimum_required(VERSION 3.10)
project(ObjectRecognition)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(classifier src/classifier.cpp)
target_link_libraries(classifier ${OpenCV_LIBS})

add_executable(threshold src/threshold.cpp)
target_link_libraries(threshold ${OpenCV_LIBS})

add_executable(morphology src/morphology.cpp)
target_link_libraries(morphology ${OpenCV_LIBS})

add_executable(segmentation src/segmentation.cpp)
target_link_libraries(segmentation ${OpenCV_LIBS})

add_executable(features_compute src/features_compute.cpp)
target_link_libraries(features_compute ${OpenCV_LIBS})

add_executable(collectTraining src/collectTraining.cpp)
target_link_libraries(collectTraining ${OpenCV_LIBS})

add_executable(evaluate src/evaluate.cpp)
target_link_libraries(evaluate ${OpenCV_LIBS})

add_executable(embedding_classifier src/embedding_classifier.cpp)
target_link_libraries(embedding_classifier ${OpenCV_LIBS})

add_executable(morphology_scratch src/morphology_scratch.cpp)
target_link_libraries(morphology_scratch ${OpenCV_LIBS})
```

Then build:
```bash
mkdir build && cd build
cmake ..
make -j4
```

---

## Tasks 1-9: How to Run & Verify

---

### Task 1: Threshold the Input Video

**What it does:** Converts each frame to grayscale and applies inverse binary thresholding so dark objects on a white background become white (255) in the binary image. Implemented from scratch with a manual pixel loop (no `cv::threshold`).

**Run the standalone demo:**
```bash
# Windows
bin\threshold.exe

# macOS
./bin/threshold
```

**Or use the integrated classifier** (also uses from-scratch thresholding):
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
| `d` | Toggle dynamic threshold (auto-adjusts based on image mean) |
| `s` | Save current frames (original + thresholded) |
| Trackbar | Adjust threshold value manually |

**How to verify:**
- Two windows appear: "Original" and "Thresholded"
- In the thresholded view, objects should appear as solid white blobs on a black background
- Adjust the trackbar until the object is cleanly separated from the background
- Press `d` to try dynamic thresholding — should auto-adapt to lighting conditions
- Press `s` to save images for the report

**Report requirements:** Include 2-3 examples of thresholded objects.

---

### Task 2: Clean Up the Binary Image (Morphological Filtering)

**What it does:** Applies opening (erosion → dilation) to remove small noise, then closing (dilation → erosion) to fill small holes. Implemented from scratch with manual pixel loops (no `cv::erode`, `cv::dilate`, or `cv::morphologyEx`). Uses a 5×5 rectangular structuring element.

**Run the standalone demo:**
```bash
# Windows
bin\morphology.exe

# macOS
./bin/morphology
```

**Run the from-scratch vs OpenCV comparison demo:**
```bash
# Windows
bin\morphology_scratch.exe

# macOS
./bin/morphology_scratch
```

**Controls:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `d` | Toggle dynamic threshold |
| `s` | Save frames (thresholded + cleaned) |
| `m` | Toggle morphology display (standalone demo only) |
| Trackbar | Adjust threshold and kernel size |

**How to verify:**
- `morphology_scratch.exe` shows 4 windows: Original, Thresholded, Cleaned (from scratch), Cleaned (OpenCV)
- **The two "Cleaned" windows should look identical** — this proves the from-scratch implementation matches OpenCV
- Small noise dots should be removed after morphological filtering
- Holes inside objects should be filled
- Press `s` to save comparison screenshots for the report

**Report requirements:** Include 2-3 examples of cleaned images (same images as Task 1). Explain your morphological strategy.

---

### Task 3: Segment the Image into Regions

**What it does:** Runs connected components analysis on the cleaned binary image and creates a colored region map where each region gets a distinct color. Small regions (below minimum area) are filtered out.

**Run the standalone demo:**
```bash
# Windows
bin\segmentation.exe

# macOS
./bin/segmentation
```

**Controls:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `d` | Toggle dynamic threshold |
| `s` | Save frames (including colored region map) |
| Trackbar | Adjust threshold and minimum region size |

**How to verify:**
- Four windows appear: Original, Thresholded, Cleaned, Region Map
- In the Region Map, each detected region should be shown in a different random color
- Small noise regions should be filtered out (only significant regions shown)
- The region count should be displayed on the original frame
- Adjust "Min Region Size" trackbar to control what counts as a valid region
- Press `s` to save the region map for the report

**Report requirements:** Include 2-3 examples of colored region maps (same images as Tasks 1-2).

---

### Task 4: Compute Features for Each Major Region

**What it does:** Computes the axis of least central moment (orientation), oriented bounding box, percent filled, aspect ratio, and Hu moment invariants for each detected region. Displays the primary axis and bounding box overlaid on the object.

**Run the standalone demo:**
```bash
# Windows
bin\features_compute.exe

# macOS
./bin/features_compute
```

**Controls:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `d` | Toggle dynamic threshold |
| `s` | Save frames and print feature vectors to console |
| Trackbar | Adjust threshold and minimum region size |

**How to verify:**
- Three windows: Original, Region Map, Features
- On the Features display, each region should show:
  - Green dot at the centroid
  - Blue oriented bounding box that rotates with the object
  - Red line showing the orientation (axis of least central moment)
  - Text showing the angle in degrees
- **Rotation test:** Rotate the object — the bounding box and axis should rotate with it
- **Translation test:** Move the object — features should stay the same
- Press `s` to print all feature vectors (Hu moments, percent filled, etc.) to the console
- Copy the console output for the report

**Report requirements:** Include 2-3 images showing axis and bounding box (same images as prior tasks). Include the computed feature vectors.

---

### Task 5: Collect Training Data

**What it does:** Captures feature vectors from known objects and stores them in a CSV file with labels. This builds the object database used for classification.

**Run the training data collector:**
```bash
# Windows — run once per object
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

**Alternatively**, use the `n` key in `classifier.exe` to add training samples interactively.

**Workflow for each object:**
1. Place the object on a white surface in front of the camera
2. Adjust the threshold trackbar until the object is cleanly segmented
3. Press **SPACE** to capture a training sample
4. Rotate the object to a different orientation
5. Repeat — capture **5-10 samples** at different rotations
6. Press **q** when done with that object
7. Move on to the next object

**Controls:**
| Key | Action |
|-----|--------|
| `SPACE` | Capture a training sample |
| `q` | Finish and move to next object |
| Trackbar | Adjust threshold |

**How to verify:**
- Console shows "Captured sample N for [object]" after each SPACE press
- After pressing `q`, it shows total samples collected
- Check `training_data/features.csv` — each line should be: `label,hu0,hu1,...,hu6,percentFilled,aspectRatio`
- File should grow with each object you train

**Report requirements:** Explain how your training system works.

---

### Task 6: Classify New Images

**What it does:** Classifies unknown objects using the training database and scaled Euclidean distance with nearest-neighbor matching. Displays the predicted label on the video output. Also detects unknown objects (not in the DB) when distance exceeds a threshold.

**Run the classifier:**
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
| `n` | Add new training sample on the fly (prompts for label) |
| `s` | Save screenshots (output, thresholded, cleaned images) |
| `+`/`-` | Adjust unknown detection threshold |
| Trackbar | Adjust threshold and minimum region size |

**How to verify:**
- Place each of your 5 trained objects in view, one at a time
- The yellow label text should show the correct object name and distance value
- **Rotation invariance:** Rotate the object — label should stay the same
- **Translation invariance:** Move the object around — label should stay the same
- **Scale invariance:** Move the object closer/farther — label should stay consistent
- **Unknown detection:** Place an object NOT in the database — it should show "unknown" (adjust +/- threshold if needed)
- Press `s` for each object to save labeled screenshots for the report

**Report requirements:** Include a result image for each category of object with the assigned label clearly shown.

---

### Task 7: Evaluate Performance (Confusion Matrix)

**What it does:** Tests the classifier on multiple images of each object at different positions/orientations and builds a 5×5 confusion matrix showing true labels vs predicted labels.

**Option A — Batch mode** (recommended):

First, create a `test_images/` directory with subdirectories for each class, each containing 3+ test images at different orientations:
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

**Option B — Interactive mode** (classify from live camera):
```bash
# Windows
bin\evaluate.exe training_data\features.csv

# macOS
./bin/evaluate training_data/features.csv
```

**Interactive controls:**
| Key | Action |
|-----|--------|
| `SPACE` | Classify current object (then type true label) |
| `r` | Print confusion matrix so far |
| `q` | Finish and print final results |
| Trackbar | Adjust threshold |

**How to verify:**
- Each cell `[i][j]` shows how many times true class `i` was predicted as class `j`
- Diagonal should have the highest numbers (correct predictions)
- Per-row accuracy and overall accuracy are printed
- `confusion_matrix.csv` is saved for the report
- Test at least 3 images per object at different positions/orientations (minimum 15 total)

**Report requirements:** Include the 5×5 confusion matrix in your report.

---

### Task 8: Capture a Demo Video

**What it does:** Record a video of `classifier.exe` running and classifying objects in real time.

**How to record:**
- **Windows:** Use OBS Studio or Windows Game Bar (`Win+G` → Record)
- **macOS:** Use QuickTime Player → File → New Screen Recording

**What to show in the video:**
1. Start the classifier
2. Place each of your 5 objects one at a time
3. Show the label being correctly assigned
4. Rotate each object to demonstrate rotation invariance
5. Move each object to demonstrate translation invariance
6. (Optional) Place an unknown object to show "unknown" detection

**How to verify:**
- Video clearly shows the predicted label on each object
- Labels stay consistent across rotations and translations
- Upload to YouTube/Google Drive and include the link in your report

**Report requirements:** Include a link to the demo video.

---

### Task 9: One-Shot Classification with CNN Embeddings

**What it does:** Uses a pre-trained ResNet18 network to compute 512-dimensional embeddings for detected objects. Classifies using SSD (sum of squared differences) nearest-neighbor with only ONE training sample per class (one-shot learning). Includes comparison mode against hand-built features.

**Pipeline (matches professor's utilities.cpp):**
1. Detect object region (threshold → morphology → connected components)
2. Compute centroid, orientation, axis projections
3. Rotate original image to align primary axis with X-axis (`prepEmbeddingImage`)
4. Crop the axis-aligned bounding box
5. Resize to 224×224
6. Forward through ResNet18 penultimate layer (`getEmbedding`) → 512-dim vector
7. Classify using SSD nearest neighbor

**Run:**
```bash
# Windows
bin\embedding_classifier.exe models\resnet18.onnx training_data\embeddings.csv training_data\features.csv

# macOS
./bin/embedding_classifier models/resnet18.onnx training_data/embeddings.csv training_data/features.csv
```

**First run — building the embedding DB:**
1. `embeddings.csv` won't exist yet, so it shows "no embed data"
2. Place object #1 in view → press **n** → type the label → one-shot embedding saved
3. Repeat for each of your 5 objects (only 1 sample needed!)
4. After all 5 are added, it classifies in real time

**Controls:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `n` | Add one-shot embedding sample (prompts for label) |
| `c` | Toggle comparison mode (shows CNN AND hand-built predictions) |
| `v` | Toggle ROI preview window (see what goes into ResNet18) |
| `s` | Save screenshot + ROI image |
| Trackbar | Adjust threshold |

**How to verify:**
- Press `v` — the ROI window should show the aligned, cropped object resized to 224×224
- Press `c` — two labels appear on each object:
  - `[CNN]` — ResNet18 embedding prediction
  - `[HBF]` — Hand-built features prediction (scaled Euclidean)
- Compare which method is correct more often
- CNN should work well with just 1 sample per class
- Hand-built features typically need 5-10 samples per class

**Report requirements:** Explain how you built the embedding. Compare CNN embedding performance vs hand-built features. Include comparison screenshots.

---

## Troubleshooting

### Camera not opening
- Check camera index: change `cv::VideoCapture(0)` to `cv::VideoCapture(1)` if you have multiple cameras
- On macOS, grant camera permission when prompted

### "Cannot open training file"
- Make sure `training_data/` directory exists: `mkdir training_data`
- Check the path is relative to your working directory (where you run the command from)

### evaluate.cpp won't compile
- Needs C++17 for `<filesystem>`: use `/std:c++17` on Windows or `-std=c++17` on macOS

### ResNet18 layer name error
- If you get an error about `"onnx_node!resnetv22_flatten0_reshape0"`, your ONNX model may use different layer names
- Debug by printing all layer names:
  ```cpp
  for (auto &n : net.getLayerNames()) std::cout << n << std::endl;
  ```
- Then update the layer name string in `getEmbedding()` function

### macOS: opencv4 not found by pkg-config
```bash
export PKG_CONFIG_PATH="/opt/homebrew/lib/pkgconfig:$PKG_CONFIG_PATH"
```

### Objects not detected
- Adjust threshold trackbar — objects should appear white in the binary image
- Make sure objects are darker than the background
- Increase lighting to make background more uniform
- Try dynamic threshold (`d` key) for automatic adaptation

### macOS: M_PI not defined
- Add `-D_USE_MATH_DEFINES` to your compile command, or the code already defines it with `#ifndef M_PI`

---

## Report Checklist

| Task | What to Include | How to Generate |
|------|-----------------|-----------------|
| 1. Threshold | 2-3 thresholded images | `threshold.exe` or `classifier.exe` → press `s` |
| 2. Morphology | 2-3 cleaned images (same objects), explain strategy | `morphology_scratch.exe` → press `s` (shows from-scratch vs OpenCV) |
| 3. Segmentation | 2-3 colored region maps (same objects) | `segmentation.exe` → press `s` |
| 4. Features | 2-3 images with axis + bounding box, feature vectors | `features_compute.exe` → press `s`, copy console output |
| 5. Training | Explain training workflow | Describe `collectTraining` usage or `n` key in classifier |
| 6. Classification | Result image for each of 5 objects with label shown | `classifier.exe` → press `s` for each object |
| 7. Evaluation | 5×5 confusion matrix | `evaluate.exe` → outputs `confusion_matrix.csv` |
| 8. Demo Video | Link to video of system running | Screen record `classifier.exe` in action |
| 9. Embedding | CNN vs hand-built comparison, explain method | `embedding_classifier.exe` → press `c` + `s` for comparison screenshots |
