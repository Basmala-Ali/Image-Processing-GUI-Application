import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
from scipy import ndimage 
from scipy import stats
from PIL import Image, ImageTk

image_path = r"C:\Users\hp\Desktop\Sec Uni Year\Semister 2\Image Processing\Project\Image.jpg"

image1 = cv2.imread(image_path)

def show_image(image1, panel):
    rgb_img = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb_img).resize((300, 300))
    imgtk = ImageTk.PhotoImage(image=im)
    panel.config(image=imgtk)
    panel.image = imgtk

def add_gaussian_noise(image, mean=0, sigma=20):
    row, col = image.shape
    gauss = np.random.normal(mean, sigma, (row, col))
    noisy = image + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_salt_and_pepper_noise(image, amount=0.02):
    row, col = image.shape
    noisy = np.copy(image)
    num_salt = int(amount * image.size * 0.5)
    num_pepper = int(amount * image.size * 0.5)
    salt_coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape]
    pepper_coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape]
    noisy[salt_coords[0], salt_coords[1]] = 255
    noisy[pepper_coords[0], pepper_coords[1]] = 0
    return noisy
    
# ----- Noise functions (Placeholder - Define if not available) -----
def add_salt_and_pepper_noise(image, amount=0.02):
    noisy = image.copy()
    num_salt = int(amount * image.size * 0.5)
    num_pepper = int(amount * image.size * 0.5)

    # Salt noise
    coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape]
    noisy[tuple(coords)] = 255

    # Pepper noise
    coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape]
    noisy[tuple(coords)] = 0

    return noisy

def add_gaussian_noise(image, mean=0, std=20):
    noise = np.random.normal(mean, std, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

# ----- Mode filter -----
def apply_mode_filter(image, kernel_size=3):
    channels = cv2.split(image)
    filtered_channels = []
    for channel in channels:
        padded = cv2.copyMakeBorder(channel, kernel_size//2, kernel_size//2,
                                    kernel_size//2, kernel_size//2, cv2.BORDER_REFLECT)
        filtered = np.zeros_like(channel)
        for i in range(channel.shape[0]):
            for j in range(channel.shape[1]):
                window = padded[i:i+kernel_size, j:j+kernel_size]
                values, counts = np.unique(window.ravel(), return_counts=True)
                mode_value = values[np.argmax(counts)]
                filtered[i, j] = mode_value
        filtered_channels.append(filtered)
    return cv2.merge(filtered_channels)

# ----- Main operation handler -----
def apply_operation(image, operation="add", value=50):
    image = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    kernel = np.ones((3, 3), np.uint8)

    # Arithmetic operations
    if operation == "add":
        return cv2.add(image, np.full_like(image, value))
    elif operation == "subtract":
        return cv2.subtract(image, np.full_like(image, value))
    elif operation == "divide":
        return cv2.divide(image, np.full_like(image, value))
    elif operation == "complement":
        return 255 - image
    elif operation == "change_red":
        image[:, :, 2] = np.clip(image[:, :, 2] + value, 0, 255)
        return image
    elif operation == "swap_r_to_g":
        image[:, :, 0], image[:, :, 1] = image[:, :, 1].copy(), image[:, :, 0].copy()
        return image
    elif operation == "eliminate_red":
        image[:, :, 2] = 0
        return image

    # Histogram-based
    elif operation == "histogram_stretching":
        Low, High = np.min(gray), np.max(gray)
        stretched = ((gray - Low) / (High - Low) * 255).astype(np.uint8)
        return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
    elif operation == "histogram_equalization":
        eq = cv2.equalizeHist(gray)
        return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

    # Morphological
    elif operation == "erosion":
        return cv2.cvtColor(cv2.erode(gray, kernel, 1), cv2.COLOR_GRAY2BGR)
    elif operation == "dilation":
        return cv2.cvtColor(cv2.dilate(gray, kernel, 1), cv2.COLOR_GRAY2BGR)
    elif operation == "opening":
        return cv2.cvtColor(cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel), cv2.COLOR_GRAY2BGR)
    elif operation == "internal_boundary":
        eroded = cv2.erode(gray, kernel, 1)
        return cv2.cvtColor(cv2.subtract(gray, eroded), cv2.COLOR_GRAY2BGR)
    elif operation == "external_boundary":
        dilated = cv2.dilate(gray, kernel, 1)
        return cv2.cvtColor(cv2.subtract(dilated, gray), cv2.COLOR_GRAY2BGR)
    elif operation == "morphological_gradient":
        dilated = cv2.dilate(gray, kernel, iterations=1)
        eroded = cv2.erode(gray, kernel, iterations=1)
        gradient = cv2.subtract(dilated, eroded)
        return cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)

    # Filters
    elif operation == "average_filter":
        return cv2.filter2D(image, -1, np.ones((3, 3), np.float32) / 9)
    elif operation == "laplacian_filter":
        kernel_lap = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel_lap)
    elif operation == "min_filter":
        r, g, b = cv2.split(image)
        return cv2.merge((ndimage.minimum_filter(r, 9),
                          ndimage.minimum_filter(g, 9),
                          ndimage.minimum_filter(b, 9)))
    elif operation == "max_filter":
        r, g, b = cv2.split(image)
        return cv2.merge((ndimage.maximum_filter(r, 9),
                          ndimage.maximum_filter(g, 9),
                          ndimage.maximum_filter(b, 9)))
    elif operation == "median_filter":
        r, g, b = cv2.split(image)
        return cv2.merge((ndimage.median_filter(r, 3),
                          ndimage.median_filter(g, 3),
                          ndimage.median_filter(b, 3)))
    elif operation == "mode_filter":
        return apply_mode_filter(image)

    # Noise and thresholding
    elif operation == "salt_pepper_avg":
        noisy = add_salt_and_pepper_noise(gray)
        return cv2.cvtColor(cv2.blur(noisy, (3, 3)), cv2.COLOR_GRAY2BGR)
    elif operation == "salt_pepper_median":
        noisy = add_salt_and_pepper_noise(gray)
        return cv2.cvtColor(cv2.medianBlur(noisy, 3), cv2.COLOR_GRAY2BGR)
    elif operation == "gaussian_averaging":
        noisy_imgs = [np.clip(gray + np.random.normal(0, 20, gray.shape), 0, 255) for _ in range(10)]
        mean_img = np.mean(noisy_imgs, axis=0).astype(np.uint8)
        return cv2.cvtColor(mean_img, cv2.COLOR_GRAY2BGR)
    elif operation == "gaussian_average_blur":
        noisy = add_gaussian_noise(gray)
        return cv2.cvtColor(cv2.blur(noisy, (5, 5)), cv2.COLOR_GRAY2BGR)

    # Thresholding
    elif operation == "global_threshold":
        _, t = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
    elif operation == "automatic_threshold":
        Theta = np.mean(gray)
        while True:
            p1, p2 = gray[gray >= Theta], gray[gray < Theta]
            m1, m2 = np.mean(p1) if p1.size else 0, np.mean(p2) if p2.size else 0
            new_theta = 0.5 * (m1 + m2)
            if abs(Theta - new_theta) < 0.5:
                break
            Theta = new_theta
        _, t = cv2.threshold(gray, Theta, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
    elif operation == "adaptive_threshold":
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY_INV, 199, 5)
        return cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)

    elif operation == "sobel_filter":
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobelx**2 + sobely**2)
        sobel = np.clip(sobel, 0, 255).astype(np.uint8)
        return cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)

# ----- UI handler -----
def operation_button_click(operation, value=None):
    result = apply_operation(image1.copy(), operation, value)
    show_image(result, result_panel)


button_colors = {
    "Addition": "#DCDCDC",  
    "Subtraction": "#C0C0C0",  
    "Divide": "#A9A9A9",  
    "Complement": "#808080",  
    "Change Red": "#B0E0E6",  
    "Swap Red to Green": "#87CEEB",  
    "Eliminate Red": "#87CEFA",
    "Histogram Stretching": "#FFFACD",  
    "Histogram Equalization": "#F0E86C",  
    "Average Filter": "#D8A3C4", 
    "Laplacian Filter": "#C68C98",  
    "Min Filter": "#FFE5B4",  
    "Max Filter": "#FFDAB3",  
    "Median Filter": "#FFCBA4", 
    "Mode Filter": "#FFBC99",   
    "Salt & Pepper Avg": "#C1E1C1",       
    "Salt & Pepper Median": "#A0D6B4",    
    "Gaussian Image Averaging": "#87BBA2",
    "Gaussian Avg Blur": "#6B9E8C",
    "Global Threshold": "#FADADD",    
    "Automatic Threshold": "#F4C2C2", 
    "Adaptive Threshold": "#E6A9B0",  
    "Sobel Filter" : "#88AA4D",
    "Image Dilation": "#D2B48C",  
    "Image Erosion": "#DEB887", 
    "Image Opening": "#CD853F",    
    "Internal Boundary": "#E6DAF0", 
    "External Boundary": "#D8BFD8",   
    "Morphological Gradient": "#CDA4DE"  
}

# Create the main window
root = tk.Tk()
root.title("Image Processing GUI")

left_frame = tk.Frame(root)
left_frame.pack(side="left", padx=10, pady=10)

# Point Operations
point_operations_frame = tk.LabelFrame(left_frame, text="Point Operations", padx=10, pady=10)
point_operations_frame.pack(padx=10, pady=10, fill="both")

value_label = tk.Label(point_operations_frame, text="Value:")
value_label.pack(padx=5, pady=5)

value_entry = tk.Entry(point_operations_frame)
value_entry.pack(padx=5, pady=5)

tk.Button(point_operations_frame, text="Addition", command=lambda: operation_button_click("add", int(value_entry.get())), bg=button_colors["Addition"]).pack(padx=5, pady=5)
tk.Button(point_operations_frame, text="Subtraction", command=lambda: operation_button_click("subtract", int(value_entry.get())), bg=button_colors["Subtraction"]).pack(padx=5, pady=5)
tk.Button(point_operations_frame, text="Divide", command=lambda: operation_button_click("divide", int(value_entry.get())), bg=button_colors["Divide"]).pack(padx=5, pady=5)
tk.Button(point_operations_frame, text="Complement", command=lambda: operation_button_click("complement"), bg=button_colors["Complement"]).pack(padx=5, pady=5)

# Color Operations
color_operations_frame = tk.LabelFrame(left_frame, text="Color Operations", padx=10, pady=10)
color_operations_frame.pack(padx=10, pady=10, fill="both")

tk.Button(color_operations_frame, text="Change Red", command=lambda: operation_button_click("change_red", 50), bg=button_colors["Change Red"]).pack(padx=5, pady=5)
tk.Button(color_operations_frame, text="Swap Red to Green", command=lambda: operation_button_click("swap_r_to_g"), bg=button_colors["Swap Red to Green"]).pack(padx=5, pady=5)
tk.Button(color_operations_frame, text="Eliminate Red", command=lambda: operation_button_click("eliminate_red"), bg=button_colors["Eliminate Red"]).pack(padx=5, pady=5)

# Image Histogram
image_histogram_frame = tk.LabelFrame(left_frame, text="Image Histogram", padx=10, pady=10)
image_histogram_frame.pack(padx=10, pady=10, fill="both")

tk.Button(image_histogram_frame, text="Histogram Stretching", command=lambda: operation_button_click("histogram_stretching"), bg=button_colors["Histogram Stretching"]).pack(padx=5, pady=5)
tk.Button(image_histogram_frame, text="Histogram Equalization", command=lambda: operation_button_click("histogram_equalization"), bg=button_colors["Histogram Equalization"]).pack(padx=5, pady=5)

# Linear Filters
linear_filters_frame = tk.LabelFrame(left_frame, text="Linear Filters", padx=10, pady=10)
linear_filters_frame.pack(padx=10, pady=10, fill="both")

tk.Button(linear_filters_frame, text="Average Filter", command=lambda: operation_button_click("average_filter"), bg=button_colors["Average Filter"]).pack(padx=5, pady=5)
tk.Button(linear_filters_frame, text="Laplacian Filter", command=lambda: operation_button_click("laplacian_filter"), bg=button_colors["Laplacian Filter"]).pack(padx=5, pady=5)


right_frame = tk.Frame(root)
right_frame.pack(side="right", padx=10, pady=10)

# Non Linear Filters
non_linear_filters_frame = tk.LabelFrame(right_frame, text="Non Linear Filters", padx=10, pady=10)
non_linear_filters_frame.pack(padx=10, pady=10, fill="both")

tk.Button(non_linear_filters_frame, text="Min Filter", command=lambda: operation_button_click("min_filter"), bg=button_colors["Min Filter"]).pack(padx=5, pady=5)
tk.Button(non_linear_filters_frame, text="Max Filter", command=lambda: operation_button_click("max_filter"), bg=button_colors["Max Filter"]).pack(padx=5, pady=5)
tk.Button(non_linear_filters_frame, text="Median Filter", command=lambda: operation_button_click("median_filter"), bg=button_colors["Median Filter"]).pack(padx=5, pady=5)
tk.Button(non_linear_filters_frame, text="Mode Filter", command=lambda: operation_button_click("mode_filter"), bg=button_colors["Mode Filter"]).pack(padx=5, pady=5)

# Restoration Operations
restoration_frame = tk.LabelFrame(right_frame, text="Restoration", padx=10, pady=10)
restoration_frame.pack(padx=10, pady=10, fill="both")

tk.Button(restoration_frame, text="Salt & Pepper Avg", command=lambda: operation_button_click("salt_pepper_avg"), bg=button_colors["Salt & Pepper Avg"]).pack(padx=5, pady=5)
tk.Button(restoration_frame, text="Salt & Pepper Median", command=lambda: operation_button_click("salt_pepper_median"), bg=button_colors["Salt & Pepper Median"]).pack(padx=5, pady=5)
tk.Button(restoration_frame, text="Gaussian Image Averaging", command=lambda: operation_button_click("gaussian_averaging"), bg=button_colors["Gaussian Image Averaging"]).pack(padx=5, pady=5)
tk.Button(restoration_frame, text="Gaussian Avg Blur", command=lambda: operation_button_click("gaussian_average_blur"), bg=button_colors["Gaussian Avg Blur"]).pack(padx=5, pady=5)

# Segmentation Operations
segmentation_frame = tk.LabelFrame(right_frame, text="Segmentation", padx=10, pady=10)
segmentation_frame.pack(padx=10, pady=10, fill="both")

tk.Button(segmentation_frame, text="Global Threshold", command=lambda: operation_button_click("global_threshold"), bg=button_colors["Global Threshold"]).pack(padx=5, pady=5)
tk.Button(segmentation_frame, text="Automatic Threshold", command=lambda: operation_button_click("automatic_threshold"), bg=button_colors["Automatic Threshold"]).pack(padx=5, pady=5)
tk.Button(segmentation_frame, text="Adaptive Threshold", command=lambda: operation_button_click("adaptive_threshold"), bg=button_colors["Adaptive Threshold"]).pack(padx=5, pady=5)

# Edge Detection Filters 
edge_detection_frame = tk.LabelFrame(right_frame, text="Edge Detection", padx=10, pady=10)
edge_detection_frame.pack(padx=10, pady=10, fill="both")
tk.Button(edge_detection_frame, text="Sobel Filter",command=lambda: operation_button_click("sobel_filter"),bg=button_colors["Sobel Filter"]).pack(padx=5, pady=5)

# إطار المورفولوجيا الرياضية
morph_frame = tk.LabelFrame(root, text="Mathematical Morphology", padx=5, pady=5)
morph_frame.pack(pady=10)

# أزرار المورفولوجيا بدرجات الرمادي
tk.Button(morph_frame, text="Image Dilation", command=lambda: operation_button_click("dilation"), bg=button_colors["Image Dilation"]).pack(padx=5, pady=2)
tk.Button(morph_frame, text="Image Erosion", command=lambda: operation_button_click("erosion"), bg=button_colors["Image Erosion"]).pack(padx=5, pady=2)
tk.Button(morph_frame, text="Image Opening", command=lambda: operation_button_click("opening"), bg=button_colors["Image Opening"]).pack(padx=5, pady=2)

# إطار استخراج البونداري
boundary_frame = tk.LabelFrame(root, text="Boundary Extraction", padx=5, pady=5)
boundary_frame.pack(pady=10)

# أزرار البونداري بدرجات البنفسجي
tk.Button(boundary_frame, text="Internal Boundary", command=lambda: operation_button_click("internal_boundary"), bg=button_colors["Internal Boundary"]).pack(padx=5, pady=2)
tk.Button(boundary_frame, text="External Boundary", command=lambda: operation_button_click("external_boundary"), bg=button_colors["External Boundary"]).pack(padx=5, pady=2)
tk.Button(boundary_frame, text="Morphological Gradient", command=lambda: operation_button_click("morphological_gradient"), bg=button_colors["Morphological Gradient"]).pack(padx=5, pady=2)


panel1 = tk.Label(root)
panel1.pack(side="left", padx=10, pady=10)

result_panel = tk.Label(root)
result_panel.pack(side="left", padx=10, pady=10)

show_image(image1, panel1)

root.mainloop()