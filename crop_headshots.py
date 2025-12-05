#!/usr/bin/env python3
"""
Professional headshot cropper using face detection.
Optimized for Apple Silicon (M4 Mac Mini).
"""

import os
import cv2
import numpy as np
from pathlib import Path

# Configuration
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")
HEADSHOT_WIDTH = 800  # Standard headshot width in pixels
HEADSHOT_HEIGHT = 1000  # Standard headshot height in pixels
ASPECT_RATIO = HEADSHOT_WIDTH / HEADSHOT_HEIGHT  # 0.8 (4:5 ratio)

# White border settings (for professional presentation)
ADD_WHITE_BORDER = True  # Set to True to add white border
BORDER_WIDTH = 20  # Border width in pixels (recommended: 15-30 for 800x1000 images)

# Professional headshot composition settings
# These are multipliers based on face height for consistent results
HEADROOM_ABOVE_FACE = 0.19  # Space above face top (as multiplier of face height) - reduced by 1/4th
SPACE_BELOW_CHIN = 1.8  # Space below chin to include shoulders (as multiplier of face height)
SPACE_SIDES = 0.5  # Space on each side to ensure shoulders are visible (as multiplier of face width)


def load_face_cascade():
    """Load OpenCV's built-in Haar Cascade face detector."""
    cascade_paths = [
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
        '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml',
        'haarcascade_frontalface_default.xml'
    ]
    
    for path in cascade_paths:
        if os.path.exists(path):
            return cv2.CascadeClassifier(path)
    
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if not cascade.empty():
            return cascade
    except:
        pass
    
    raise FileNotFoundError("Could not load Haar Cascade face detector. Please ensure OpenCV is properly installed.")


def detect_head_top(image, face_y, face_x, face_w, face_h):
    """
    Detect the top of the head by finding where grey background transitions to person.
    Uses multiple methods for robust detection.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Method 1: Sample background color from multiple edge locations
    bg_samples = []
    # Top edge
    for y in range(0, min(10, h)):
        for x in [0, w//4, w//2, 3*w//4, w-1]:
            if x < w:
                bg_samples.append(gray[y, x])
    # Side edges
    for x in [0, w-1]:
        for y in range(0, min(h, 50)):
            bg_samples.append(gray[y, x])
    
    if len(bg_samples) == 0:
        return face_y  # Fallback
    
    bg_color = np.median(bg_samples)
    bg_std = np.std(bg_samples)
    bg_threshold = max(25, bg_std * 2)  # Adaptive threshold
    
    # Method 2: Scan from top down to find first non-background pixel
    center_x = int(face_x + face_w / 2)
    scan_width = min(face_w * 1.5, w - center_x, center_x)
    scan_start_x = max(0, int(center_x - scan_width / 2))
    scan_end_x = min(w, int(center_x + scan_width / 2))
    
    # Scan from top of image down to face
    head_top = face_y  # Default
    consecutive_non_bg = 0
    required_consecutive = 3  # Need 3 consecutive rows to confirm head
    
    for y in range(0, min(face_y, h)):
        region = gray[y, scan_start_x:scan_end_x]
        if len(region) == 0:
            continue
        
        # Check how many pixels differ from background
        diff_from_bg = np.abs(region.astype(np.float32) - bg_color)
        non_bg_pixels = np.sum(diff_from_bg > bg_threshold)
        non_bg_ratio = non_bg_pixels / len(region)
        
        # If significant portion is non-background, likely head/hair
        if non_bg_ratio > 0.25:  # 25% threshold
            consecutive_non_bg += 1
            if consecutive_non_bg >= required_consecutive:
                head_top = y - required_consecutive + 1  # Go back to first detection
                break
        else:
            consecutive_non_bg = 0
    
    # Method 3: Also scan upward from face as backup
    # This catches cases where top-down scan might miss
    backup_head_top = face_y
    scan_up_start = max(0, int(face_y - face_h * 1.5))
    
    for y in range(scan_up_start, face_y):
        region = gray[y, scan_start_x:scan_end_x]
        if len(region) == 0:
            continue
        
        diff_from_bg = np.abs(region.astype(np.float32) - bg_color)
        non_bg_pixels = np.sum(diff_from_bg > bg_threshold)
        non_bg_ratio = non_bg_pixels / len(region)
        
        if non_bg_ratio > 0.3:
            backup_head_top = y
            break
    
    # Use the higher (earlier) detection
    head_top = min(head_top, backup_head_top)
    
    # Add safety margin - ensure we don't crop the head
    safety_margin = int(face_h * 0.1)  # 10% of face height as safety
    head_top = max(0, head_top - safety_margin)
    
    return head_top


def detect_body_edges(image, face_x, face_y, face_w, face_h):
    """
    Detect left and right edges of the body by finding where grey background 
    transitions to person on the sides. Returns (left_edge, right_edge).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # Sample background color from edges
    bg_samples = []
    # Left edge
    for x in range(0, min(10, w)):
        for y in [0, h//4, h//2, 3*h//4, h-1]:
            if y < h:
                bg_samples.append(gray[y, x])
    # Right edge
    for x in range(max(0, w-10), w):
        for y in [0, h//4, h//2, 3*h//4, h-1]:
            if y < h:
                bg_samples.append(gray[y, x])
    
    if len(bg_samples) == 0:
        return face_x, face_x + face_w  # Fallback to face edges
    
    bg_color = np.median(bg_samples)
    bg_std = np.std(bg_samples)
    bg_threshold = max(25, bg_std * 2)
    
    # Scan horizontally to find body edges
    # Focus on the area around shoulders (below face)
    scan_y_start = face_y + face_h
    scan_y_end = min(h, face_y + int(face_h * 2.5))  # Scan down to shoulder area
    scan_y_center = (scan_y_start + scan_y_end) // 2
    
    # Detect left edge - scan from left towards face
    left_edge = face_x
    scan_start_x = max(0, face_x - int(face_w * 2))
    
    for x in range(scan_start_x, face_x):
        # Sample vertical region around shoulder level
        sample_y_start = max(0, scan_y_center - int(face_h * 0.3))
        sample_y_end = min(h, scan_y_center + int(face_h * 0.3))
        region = gray[sample_y_start:sample_y_end, x]
        
        if len(region) == 0:
            continue
        
        diff_from_bg = np.abs(region.astype(np.float32) - bg_color)
        non_bg_pixels = np.sum(diff_from_bg > bg_threshold)
        non_bg_ratio = non_bg_pixels / len(region)
        
        if non_bg_ratio > 0.3:  # Found body
            left_edge = x
            break
    
    # Detect right edge - scan from right towards face
    right_edge = face_x + face_w
    scan_end_x = min(w, face_x + face_w + int(face_w * 2))
    
    for x in range(scan_end_x - 1, face_x + face_w, -1):
        # Sample vertical region around shoulder level
        sample_y_start = max(0, scan_y_center - int(face_h * 0.3))
        sample_y_end = min(h, scan_y_center + int(face_h * 0.3))
        region = gray[sample_y_start:sample_y_end, x]
        
        if len(region) == 0:
            continue
        
        diff_from_bg = np.abs(region.astype(np.float32) - bg_color)
        non_bg_pixels = np.sum(diff_from_bg > bg_threshold)
        non_bg_ratio = non_bg_pixels / len(region)
        
        if non_bg_ratio > 0.3:  # Found body
            right_edge = x
            break
    
    return left_edge, right_edge


def detect_face(image, face_cascade):
    """
    Detect the largest face in the image using Haar Cascade.
    Returns bounding box coordinates or None if no face detected.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    if len(faces) == 0:
        return None
    
    # Find the largest face
    largest_face = None
    largest_area = 0
    
    for (x, y, w, h) in faces:
        area = w * h
        if area > largest_area:
            largest_area = area
            largest_face = {
                'x': x,
                'y': y,
                'width': w,
                'height': h
            }
    
    return largest_face


def calculate_crop_box(face_box, image_width, image_height, head_top_y=None, body_left=None, body_right=None):
    """
    Calculate crop box for professional headshot with consistent headroom.
    Returns crop coordinates that maintain proper aspect ratio.
    head_top_y: Detected top of head (if available), otherwise uses face_y
    body_left, body_right: Detected body edges for better horizontal centering
    """
    face_x = face_box['x']
    face_y = face_box['y']
    face_w = face_box['width']
    face_h = face_box['height']
    
    # Use detected head top if available, otherwise use face_y
    if head_top_y is not None and head_top_y < face_y:
        # Calculate headroom from actual head top
        # Add extra safety margin to ensure head is never cropped
        distance_from_head_top = face_y - head_top_y
        headroom_pixels = distance_from_head_top + (face_h * HEADROOM_ABOVE_FACE)
        # Add additional safety buffer
        headroom_pixels += int(face_h * 0.15)  # 15% extra safety
    else:
        # Fallback to face-based calculation with extra margin
        headroom_pixels = face_h * (HEADROOM_ABOVE_FACE + 0.3)  # Extra margin
    
    # Calculate desired dimensions based on face size
    # Total height needed: headroom + face + space below (to include shoulders)
    desired_height = headroom_pixels + face_h * (1 + SPACE_BELOW_CHIN)
    
    # Calculate width to maintain aspect ratio
    desired_width = desired_height * ASPECT_RATIO
    
    # Ensure width accommodates shoulders (shoulders are typically 1.5-2x face width)
    # Add extra width to ensure both shoulders are visible
    shoulder_width = face_w * 2.2  # Estimate shoulder width
    min_width = max(shoulder_width, face_w * (1 + 2 * SPACE_SIDES))
    
    if desired_width < min_width:
        desired_width = min_width
        desired_height = desired_width / ASPECT_RATIO
    
    # Scale down if crop is larger than image (maintain aspect ratio)
    if desired_width > image_width:
        scale = image_width / desired_width
        desired_width = image_width
        desired_height = desired_height * scale
    if desired_height > image_height:
        scale = image_height / desired_height
        desired_height = image_height
        desired_width = desired_width * scale
    
    # Calculate crop position for vertical centering
    # Use head_top_y if detected, otherwise use face_y
    if head_top_y is not None and head_top_y < face_y:
        # Position crop starting from head top with headroom
        # Add extra safety to ensure head is never cropped
        safety_buffer = int(face_h * 0.15)
        crop_y = head_top_y - (face_h * HEADROOM_ABOVE_FACE) - safety_buffer
    else:
        # Fallback: center on face with extra headroom
        face_center_y = face_y + face_h / 2
        crop_y = face_center_y - desired_height / 2
        # Ensure minimum headroom with safety margin
        min_crop_y = face_y - headroom_pixels
        if crop_y < min_crop_y:
            crop_y = min_crop_y
    
    # Horizontal: center on body/subject, not just face
    if body_left is not None and body_right is not None:
        # Use body center for better horizontal centering
        body_center_x = (body_left + body_right) / 2
        crop_x = body_center_x - desired_width / 2
    else:
        # Fallback: center on face
        face_center_x = face_x + face_w / 2
        crop_x = face_center_x - desired_width / 2
    
    # Adjust to fit within image boundaries
    if crop_x < 0:
        crop_x = 0
    if crop_x + desired_width > image_width:
        crop_x = image_width - desired_width
    
    if crop_y < 0:
        crop_y = 0
    if crop_y + desired_height > image_height:
        crop_y = image_height - desired_height
    
    # Ensure we don't go negative
    crop_x = max(0, crop_x)
    crop_y = max(0, crop_y)
    crop_w = min(desired_width, image_width - crop_x)
    crop_h = min(desired_height, image_height - crop_y)
    
    return int(crop_x), int(crop_y), int(crop_w), int(crop_h)


def crop_headshot(input_path, output_path, face_cascade):
    """
    Process a single image: detect face and crop to headshot.
    """
    print(f"Processing: {input_path.name}")
    
    image = cv2.imread(str(input_path))
    if image is None:
        print(f"  Error: Could not read image {input_path}")
        return False
    
    original_height, original_width = image.shape[:2]
    
    # Detect face
    face_box = detect_face(image, face_cascade)
    
    if face_box is None:
        print(f"  Warning: No face detected in {input_path.name}")
        # Fallback: center crop maintaining aspect ratio
        if original_width / original_height > ASPECT_RATIO:
            # Image is wider - fit to height
            crop_h = original_height
            crop_w = int(crop_h * ASPECT_RATIO)
        else:
            # Image is taller - fit to width
            crop_w = original_width
            crop_h = int(crop_w / ASPECT_RATIO)
        
        crop_x = (original_width - crop_w) // 2
        crop_y = (original_height - crop_h) // 2
    else:
        # Detect head top using background color detection
        head_top_y = detect_head_top(
            image, 
            face_box['y'], 
            face_box['x'], 
            face_box['width'],
            face_box['height']
        )
        
        # Detect body edges for better horizontal centering
        body_left, body_right = detect_body_edges(
            image,
            face_box['x'],
            face_box['y'],
            face_box['width'],
            face_box['height']
        )
        
        # Calculate optimal crop box with head top and body edge detection
        crop_x, crop_y, crop_w, crop_h = calculate_crop_box(
            face_box, original_width, original_height, head_top_y, body_left, body_right
        )
    
    # Crop the image
    cropped = image[crop_y:crop_y+crop_h, crop_x:crop_x+crop_w]
    
    if cropped.shape[0] == 0 or cropped.shape[1] == 0:
        print(f"  Error: Invalid crop dimensions")
        return False
    
    # Resize to standard headshot dimensions
    cropped_resized = cv2.resize(cropped, (HEADSHOT_WIDTH, HEADSHOT_HEIGHT), 
                                 interpolation=cv2.INTER_LANCZOS4)
    
    # Add white border if enabled (for professional presentation)
    if ADD_WHITE_BORDER:
        final_image = cv2.copyMakeBorder(
            cropped_resized,
            BORDER_WIDTH, BORDER_WIDTH, BORDER_WIDTH, BORDER_WIDTH,
            cv2.BORDER_CONSTANT,
            value=[255, 255, 255]  # White border
        )
    else:
        final_image = cropped_resized
    
    # Save with highest quality (100% JPEG quality for maximum quality)
    cv2.imwrite(str(output_path), final_image, 
                [cv2.IMWRITE_JPEG_QUALITY, 100])
    
    print(f"  ✓ Saved: {output_path.name}")
    return True


def main():
    """Main function to process all images in input directory."""
    print("Loading face detection model...")
    try:
        face_cascade = load_face_cascade()
        print("  ✓ Model loaded\n")
    except Exception as e:
        print(f"  ✗ Error loading face detector: {e}")
        return
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    image_extensions = {'.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG'}
    image_files = [f for f in INPUT_DIR.iterdir() 
                   if f.suffix in image_extensions]
    
    if not image_files:
        print(f"No image files found in {INPUT_DIR}")
        return
    
    print(f"Found {len(image_files)} image(s) to process\n")
    
    success_count = 0
    for image_file in sorted(image_files):
        output_file = OUTPUT_DIR / f"{image_file.stem}_headshot.jpg"
        if crop_headshot(image_file, output_file, face_cascade):
            success_count += 1
        print()
    
    print(f"Processing complete: {success_count}/{len(image_files)} images processed successfully")


if __name__ == "__main__":
    main()
