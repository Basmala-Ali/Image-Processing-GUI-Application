# 🖼️ Image Processing GUI Project

## 📌 Overview

This project is an **Image Processing Application** built with
**Python**, **OpenCV**, **NumPy**, **SciPy**, and **Tkinter**.\
It provides an interactive **GUI** to apply various image processing
operations including **point operations, filtering, noise handling,
histogram equalization, segmentation, morphology, and edge detection**.

------------------------------------------------------------------------

## 🚀 Features

### 🔹 Point Operations

-   Addition, Subtraction, Division
-   Complement (Negative)

### 🔹 Color Operations

-   Change Red Channel
-   Swap Red ↔ Green
-   Eliminate Red Channel

### 🔹 Histogram Operations

-   Histogram Stretching
-   Histogram Equalization

### 🔹 Filters

-   **Linear Filters**: Average, Laplacian
-   **Non-Linear Filters**: Minimum, Maximum, Median, Mode

### 🔹 Image Restoration

-   Salt & Pepper Noise (Average & Median Filtering)
-   Gaussian Noise + Averaging
-   Gaussian Noise + Blur

### 🔹 Image Segmentation

-   Global Thresholding
-   Automatic Thresholding (θ method)
-   Adaptive Thresholding

### 🔹 Edge Detection

-   Sobel Filter

### 🔹 Mathematical Morphology

-   Erosion, Dilation, Opening
-   Internal & External Boundary
-   Morphological Gradient

------------------------------------------------------------------------

## 🛠️ Technologies Used

-   **Python 3.x**
-   **OpenCV** -- image processing
-   **NumPy & SciPy** -- mathematical operations & filtering
-   **PIL (Pillow)** -- image handling
-   **Tkinter** -- GUI framework

------------------------------------------------------------------------

## 📷 GUI Preview

The interface provides: - **Left Panel** → Controls (buttons grouped by
category) - **Right Panel** → Processed Image - **Original Image** is
displayed side by side with results

------------------------------------------------------------------------

## 📂 Project Structure

    ├── Image Project.py         # Main Python script (GUI + operations)
    ├── _Image Project's Documentation_.pdf  # Detailed explanation of operations
    ├── Image.jpg                # Example input image
    └── README.md                # Project description

------------------------------------------------------------------------

## ▶️ How to Run

1.  Install dependencies:

    ``` bash
    pip install opencv-python numpy scipy pillow
    ```

2.  Run the script:

    ``` bash
    python "Image Project.py"
    ```

3.  The GUI will open. Use the buttons to apply different operations.

------------------------------------------------------------------------

## 📌 Notes

-   Update the **`image_path`** inside `Image Project.py` to point to
    your own image, or modify the script to use a file dialog for
    dynamic selection.
-   Duplicate definitions of noise functions exist; they can be
    simplified.

------------------------------------------------------------------------

## ✨ Future Improvements

-   Add file upload option instead of hardcoded path
-   Add save button to export processed images
-   Improve GUI styling (modernize with ttk or custom themes)
