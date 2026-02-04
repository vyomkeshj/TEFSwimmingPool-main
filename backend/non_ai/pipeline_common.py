import cv2
import numpy as np
import os
import time
import json
import csv
import shutil
from pathlib import Path
from PIL import Image, ImageDraw


pipeline_start_time = time.time()
stage_times = {}


def start_stage_timer():
    return time.time()


def end_stage_timer(stage_name, start_time):
    elapsed = time.time() - start_time
    stage_times[stage_name] = elapsed
    return elapsed


def clear_output_folder(output_path):
    """Delete all contents of output folder to start fresh"""
    try:
        if os.path.exists(output_path):
            print(f"Clearing output folder: {output_path}")
            shutil.rmtree(output_path)
            print("Output folder cleared")
        os.makedirs(output_path, exist_ok=True)
        print("Fresh output folder created")
    except Exception as e:
        print(f"Warning: Could not clear output folder: {e}")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif"}
PADDING = 1


def clamp(v, lo, hi):
    return max(lo, min(v, hi))


def read_points_and_threshold_from_csv(path):
    """Read X,Y points and threshold from a CSV file with header containing X, Y, and D columns"""
    points = []
    threshold = 120

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Points file not found: {path}")

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV has no header")

        x_key = next((k for k in reader.fieldnames if k and k.strip().lower() == "x"), None)
        y_key = next((k for k in reader.fieldnames if k and k.strip().lower() == "y"), None)
        d_key = next((k for k in reader.fieldnames if k and k.strip().lower() == "d"), None)

        if x_key is None or y_key is None:
            raise ValueError("CSV must contain 'X' and 'Y' columns")

        threshold_read = False
        for row in reader:
            try:
                x = int(float(row[x_key]))
                y = int(float(row[y_key]))
                points.append((x, y))

                if d_key and not threshold_read and row[d_key].strip():
                    try:
                        threshold_value = int(float(row[d_key]))
                        if 0 <= threshold_value <= 255:
                            threshold = threshold_value
                            threshold_read = True
                    except Exception:
                        pass
            except Exception:
                continue

    if not points:
        raise ValueError("No valid points found in CSV")

    return points, threshold


def create_polygon_mask(img_size, polygon_points):
    """Create a grayscale mask image with the polygon filled"""
    mask = Image.new("L", img_size, 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(polygon_points, fill=255)
    return mask


def compute_bbox_from_mask(mask, pad, img_w, img_h):
    """Compute bounding box of non-zero area in mask"""
    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError("Polygon mask is empty (no area).")

    left, upper, right, lower = bbox
    left = clamp(left - pad, 0, img_w)
    upper = clamp(upper - pad, 0, img_h)
    right = clamp(right + pad, 0, img_w)
    lower = clamp(lower + pad, 0, img_h)

    if right <= left or lower <= upper:
        raise ValueError("Computed bounding box is invalid after padding/clamping.")

    return left, upper, right, lower


def crop_polygon_for_image(img_path, clamped_points, pad, out_path):
    """Crop polygon area from a single image and save as PNG with transparency"""
    with Image.open(img_path) as img:
        img_rgba = img.convert("RGBA")
        img_w, img_h = img_rgba.size

        mask = create_polygon_mask((img_w, img_h), clamped_points)
        left, upper, right, lower = compute_bbox_from_mask(mask, pad, img_w, img_h)

        cropped_img = img_rgba.crop((left, upper, right, lower))
        cropped_mask = mask.crop((left, upper, right, lower))

        if cropped_mask.mode != "L":
            cropped_mask = cropped_mask.convert("L")

        out_img = Image.new("RGBA", cropped_img.size, (0, 0, 0, 0))
        out_img.paste(cropped_img, (0, 0), mask=cropped_mask)

        out_dir = os.path.dirname(out_path) or "."
        os.makedirs(out_dir, exist_ok=True)
        out_img.save(out_path, format="PNG")

        return out_path


def gather_image_files_from_folder(folder_path):
    """Return list of image file paths in folder"""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Image folder not found: {folder_path}")

    files = []
    for name in os.listdir(folder_path):
        full = os.path.join(folder_path, name)
        if os.path.isfile(full):
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTS:
                files.append(full)

    return sorted(files)


def run_code1(script_dir, img_input, points_input):
    """CODE1: Polygon cropping from images - returns threshold value"""
    print("\n" + "=" * 70)
    print("STAGE 1: POLYGON CROPPING (CODE1)")
    print("=" * 70)

    code1_start = start_stage_timer()
    output_dir = os.path.join(script_dir, "output", "extyractdata")
    os.makedirs(output_dir, exist_ok=True)

    try:
        points, threshold = read_points_and_threshold_from_csv(points_input)
        print(f"Loaded {len(points)} polygon points from CSV")
        print(f"Threshold value from column D: {threshold}")
    except Exception as e:
        print(f"Error reading points file: {e}")
        return False, 120

    if os.path.isfile(img_input):
        image_files = [img_input]
    elif os.path.isdir(img_input):
        try:
            image_files = gather_image_files_from_folder(img_input)
            if not image_files:
                print(f"No images found in folder: {img_input}")
                return False, threshold
        except Exception as e:
            print(f"Error accessing folder: {e}")
            return False, threshold
    else:
        print(f"Image path does not exist: {img_input}")
        return False, threshold

    print(f"Found {len(image_files)} image(s) to process")

    processed = 0
    errors = []

    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size

            clamped_points = [
                (clamp(int(x), 0, max(0, img_w - 1)), clamp(int(y), 0, max(0, img_h - 1)))
                for x, y in points
            ]

            base = os.path.splitext(os.path.basename(img_path))[0]
            out_name = f"{base}_polygon.png"
            out_path = os.path.join(output_dir, out_name)

            crop_polygon_for_image(img_path, clamped_points, PADDING, out_path)
            print(f"  OK {os.path.basename(img_path)} -> {out_name}")
            processed += 1

        except Exception as e:
            errors.append((img_path, str(e)))
            print(f"  ERROR {os.path.basename(img_path)}: {e}")

    code1_time = end_stage_timer("CODE1_POLYGON_CROPPING", code1_start)

    print(f"\nCODE1 Summary: {processed} processed, {len(errors)} errors")
    print(f"CODE1 Time: {code1_time:.4f} seconds")
    print("=" * 70)

    return processed > 0, threshold


def create_output_directories(base_output_path):
    folders = {
        "blue_filter": os.path.join(base_output_path, "blue_filter"),
        "binary_images": os.path.join(base_output_path, "binary_images"),
        "results": os.path.join(base_output_path, "results"),
        "final_results": os.path.join(base_output_path, "final_results"),
    }

    for folder_path in folders.values():
        os.makedirs(folder_path, exist_ok=True)

    return folders


def stage_1_blue_filtering(image_path, output_dir, image_name):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_blue = np.array([85, 50, 50])
        upper_blue = np.array([135, 255, 255])

        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)

        result = cv2.bitwise_and(img, img, mask=blue_mask)

        output_filename = f"{image_name}_blue_filtered_result.png"
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, result)

        return output_path

    except Exception:
        return None


def stage_2_binary_threshold(image_path, output_dir, image_name, threshold):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary_image = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        output_filename = f"{image_name}_binary_image_threshold_{threshold}.png"
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, binary_image)

        return output_path

    except Exception:
        return None


def stage_3_extract_middle_region(image_path, results_dir, final_results_dir, image_name):
    try:
        binary_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if binary_image is None:
            return None

        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return None

        min_area = 500
        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        if not valid_contours:
            return None

        largest_contour = max(valid_contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)

        roi_binary = binary_image[y : y + h, x : x + w]

        white_pixels = cv2.countNonZero(roi_binary)
        total_pixels = roi_binary.shape[0] * roi_binary.shape[1]
        black_pixels = total_pixels - white_pixels

        has_white = white_pixels > 0
        has_black = black_pixels > 0

        if has_white and has_black:
            output_filename = f"{image_name}_01_middle_region_binary.png"
            output_path = os.path.join(final_results_dir, output_filename)
            cv2.imwrite(output_path, roi_binary)
            return {"status": "ACCEPTED", "path": output_path}

        return {"status": "REJECTED", "reason": "Pure white region"}

    except Exception:
        return None


def get_supported_image_files(folder_path):
    supported_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    image_files = []

    for file in os.listdir(folder_path):
        if os.path.isfile(os.path.join(folder_path, file)):
            ext = os.path.splitext(file)[1].lower()
            if ext in supported_extensions:
                image_files.append(file)

    return sorted(image_files)


def run_code2(script_dir, threshold):
    """CODE2: Blue filtering and binary threshold"""
    print("\n" + "=" * 70)
    print("STAGE 2: BLUE FILTER AND BINARY THRESHOLD (CODE2)")
    print("=" * 70)

    code2_start = start_stage_timer()

    input_folder = os.path.join(script_dir, "output", "extyractdata")
    output_base = os.path.join(script_dir, "output")
    output_folders = create_output_directories(output_base)

    if not os.path.exists(input_folder):
        print(f"Input folder not found: {input_folder}")
        return False

    image_files = get_supported_image_files(input_folder)
    if not image_files:
        print(f"No images found in: {input_folder}")
        return False

    print(f"Found {len(image_files)} images | Threshold: {threshold}")

    successful = 0
    failed = 0

    for image_file in image_files:
        image_path = os.path.join(input_folder, image_file)
        image_name = os.path.splitext(image_file)[0]

        stage1_output = stage_1_blue_filtering(image_path, output_folders["blue_filter"], image_name)
        if not stage1_output:
            failed += 1
            print(f"  ERROR {image_file}: Blue filter failed")
            continue

        stage2_output = stage_2_binary_threshold(stage1_output, output_folders["binary_images"], image_name, threshold)
        if not stage2_output:
            failed += 1
            print(f"  ERROR {image_file}: Binary threshold failed")
            continue

        stage3_output = stage_3_extract_middle_region(
            stage2_output, output_folders["results"], output_folders["final_results"], image_name
        )

        if stage3_output and stage3_output["status"] == "ACCEPTED":
            successful += 1
            print(f"  OK {image_file}: ACCEPTED")
        else:
            failed += 1
            reason = stage3_output["reason"] if stage3_output else "Processing error"
            print(f"  ERROR {image_file}: REJECTED - {reason}")

    code2_time = end_stage_timer("CODE2_BLUE_FILTER", code2_start)

    print(f"\nCODE2 Summary: {successful} accepted, {failed} failed")
    print(f"CODE2 Time: {code2_time:.4f} seconds")
    print("=" * 70)

    return successful > 0


def read_image_safe(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def to_gray(img):
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def save_png(img, out_path):
    success, enc = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError(f"Failed to encode {out_path}")
    enc.tofile(str(out_path))


def compute_gradient(gray, use_scharr=False, ksize=3):
    if use_scharr:
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_DEFAULT)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_DEFAULT)
    else:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize, borderType=cv2.BORDER_DEFAULT)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize, borderType=cv2.BORDER_DEFAULT)
    return gx, gy


def process_gradient_file(path, vis_dir, bin_dir):
    img = read_image_safe(path)
    if img is None:
        return False

    gray = to_gray(img)
    if gray is None:
        return False

    gx, gy = compute_gradient(gray, use_scharr=False, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    maxv = mag.max() if mag.size else 0.0
    if maxv > 0:
        vis = (mag / maxv) * 255.0
    else:
        vis = np.zeros_like(mag)

    vis_u8 = np.uint8(np.clip(vis, 0, 255))

    thresh_value = 30
    mask = (mag >= thresh_value).astype(np.uint8) * 255

    out_vis = vis_dir / (path.stem + "_gt.png")
    out_bin = bin_dir / (path.stem + "_gt_bin.png")

    try:
        save_png(vis_u8, out_vis)
        save_png(mask, out_bin)
        return True
    except Exception:
        return False


def run_code3(script_dir):
    """CODE3: Gradient analysis"""
    print("\n" + "=" * 70)
    print("STAGE 3: GRADIENT ANALYSIS (CODE3)")
    print("=" * 70)

    code3_start = start_stage_timer()

    output_dir = Path(script_dir) / "output"
    final_results_dir = output_dir / "final_results"
    vis_dir = output_dir / "vis"
    bin_dir = output_dir / "bin"

    if not final_results_dir.exists():
        print(f"Input folder not found: {final_results_dir}")
        return False

    try:
        vis_dir.mkdir(parents=True, exist_ok=True)
        bin_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Failed to create output directories: {e}")
        return False

    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    files = [p for p in final_results_dir.iterdir() if p.suffix.lower() in supported_exts and p.is_file()]

    if not files:
        print(f"No images found in: {final_results_dir}")
        return False

    print(f"Found {len(files)} images to process")

    processed = 0
    failed = 0

    for p in files:
        try:
            if process_gradient_file(p, vis_dir, bin_dir):
                processed += 1
                print(f"  OK {p.name}")
            else:
                failed += 1
                print(f"  ERROR {p.name}: Processing failed")
        except Exception as e:
            failed += 1
            print(f"  ERROR {p.name}: {e}")

    code3_time = end_stage_timer("CODE3_GRADIENT", code3_start)

    print(f"\nCODE3 Summary: {processed} processed, {failed} failed")
    print(f"CODE3 Time: {code3_time:.4f} seconds")
    print("=" * 70)

    return processed > 0


def detect_defects(roi_image, min_region_area=10, border_margin=2, severity_threshold_pct=2.0):
    """Detect black region defects in image"""
    try:
        if len(roi_image.shape) == 3:
            gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_image.copy()

        height, width = gray.shape
        total_pixels = height * width

        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        white_pixel_count = cv2.countNonZero(binary)
        black_pixel_count = total_pixels - white_pixel_count

        black_binary = cv2.bitwise_not(binary)
        num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(black_binary, connectivity=8)

        internal_defects = []

        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < min_region_area:
                continue

            x = stats[label_id, cv2.CC_STAT_LEFT]
            y = stats[label_id, cv2.CC_STAT_TOP]
            w = stats[label_id, cv2.CC_STAT_WIDTH]
            h = stats[label_id, cv2.CC_STAT_HEIGHT]

            at_border = (y < border_margin) or (y + h > height - border_margin) or \
                        (x < border_margin) or (x + w > width - border_margin)
            if at_border:
                continue

            aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
            min_dimension = min(w, h)

            if 0.5 < aspect_ratio < 2.0 and min_dimension >= 8:
                area_pct = (area / total_pixels) * 100
                if area_pct > severity_threshold_pct:
                    internal_defects.append({"area": area, "area_pct": area_pct})

        if len(internal_defects) > 0:
            total_defect_area = sum([d["area"] for d in internal_defects])
            defect_pct = (total_defect_area / total_pixels) * 100

            if defect_pct > 20:
                severity = "SEVERE"
            elif defect_pct > 10:
                severity = "MODERATE"
            else:
                severity = "MINOR"

            return {
                "has_defect": True,
                "classification": "OBJECT",
                "severity": severity,
                "defect_count": len(internal_defects),
                "defect_percentage": defect_pct,
            }

        if black_pixel_count / total_pixels > 0.5:
            return {
                "has_defect": True,
                "classification": "WATER",
                "severity": "WATER",
                "defect_count": 0,
                "defect_percentage": 0,
            }

        return {
            "has_defect": False,
            "classification": "CLEAN",
            "severity": "NONE",
            "defect_count": 0,
            "defect_percentage": 0,
        }

    except Exception as e:
        return {
            "has_defect": False,
            "classification": "ERROR",
            "severity": "ERROR",
            "defect_count": 0,
            "defect_percentage": 0,
            "error": str(e),
        }


def run_code4(script_dir):
    """CODE4: Defect detection and classification"""
    print("\n" + "=" * 70)
    print("STAGE 4: DEFECT DETECTION AND CLASSIFICATION (CODE4)")
    print("=" * 70)

    code4_start = start_stage_timer()

    output_dir = Path(script_dir) / "output"
    bin_dir = output_dir / "bin"
    defective_grid_dir = output_dir / "defective_grid"

    if not bin_dir.exists():
        print(f"Input folder not found: {bin_dir}")
        return False

    defective_grid_dir.mkdir(parents=True, exist_ok=True)

    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    files = [p for p in bin_dir.iterdir() if p.suffix.lower() in supported_exts and p.is_file()]

    if not files:
        print(f"No images found in: {bin_dir}")
        return False

    print(f"Found {len(files)} images to analyze")

    results = []
    clean_count = 0
    object_count = 0
    water_count = 0

    for file_path in files:
        image = cv2.imread(str(file_path))
        if image is None:
            print(f"  ERROR {file_path.name}: Failed to load")
            continue

        result = detect_defects(image)
        result["image_name"] = file_path.stem
        results.append(result)

        classification = result["classification"]

        if classification == "CLEAN":
            clean_count += 1
            print(f"  OK {file_path.name}: CLEAN")
        elif classification == "OBJECT":
            object_count += 1
            dest_path = defective_grid_dir / f"{file_path.stem}_{result['severity']}.png"
            cv2.imwrite(str(dest_path), image)
            print(f"  WARN {file_path.name}: OBJECT ({result['severity']}) - Saved to defective_grid")
        elif classification == "WATER":
            water_count += 1
            dest_path = defective_grid_dir / f"{file_path.stem}_WATER.png"
            cv2.imwrite(str(dest_path), image)
            print(f"  WARN {file_path.name}: WATER - Saved to defective_grid")

    json_path = defective_grid_dir / "defect_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nJSON report saved: {json_path}")

    code4_time = end_stage_timer("CODE4_DEFECT_DETECTION", code4_start)

    print("\nCODE4 Summary:")
    print(f"  Clean: {clean_count}")
    print(f"  Object (defect): {object_count}")
    print(f"  Water: {water_count}")
    print(f"  Total: {len(results)}")
    print(f"CODE4 Time: {code4_time:.4f} seconds")
    print("=" * 70)

    return True

