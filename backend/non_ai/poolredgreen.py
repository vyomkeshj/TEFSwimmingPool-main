import os
import sys

sys.path.append(os.path.dirname(__file__))
from pipeline_common import (  # noqa: F401
    clear_output_folder,
    run_code1,
    run_code3,
    run_code4,
    start_stage_timer,
    end_stage_timer,
    get_supported_image_files,
)
import cv2


def run_code2(script_dir, threshold):
    """CODE2: Red/Green binary threshold (no blue filter)"""
    print("\n" + "=" * 70)
    print("STAGE 2: BINARY THRESHOLD (RED/GREEN)")
    print("=" * 70)

    code2_start = start_stage_timer()

    input_folder = os.path.join(script_dir, "output", "extyractdata")
    output_base = os.path.join(script_dir, "output")
    binary_dir = os.path.join(output_base, "binary_images")
    final_results_dir = os.path.join(output_base, "final_results")

    os.makedirs(binary_dir, exist_ok=True)
    os.makedirs(final_results_dir, exist_ok=True)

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

        img = cv2.imread(image_path)
        if img is None:
            failed += 1
            print(f"  ERROR {image_file}: Failed to load")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary_image = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        bin_name = f"{image_name}_binary_th{threshold}.png"
        bin_path = os.path.join(binary_dir, bin_name)
        cv2.imwrite(bin_path, binary_image)

        final_name = f"{image_name}_binary.png"
        final_path = os.path.join(final_results_dir, final_name)
        cv2.imwrite(final_path, binary_image)

        successful += 1
        print(f"  OK {image_file}: saved {bin_name}")

    code2_time = end_stage_timer("CODE2_BINARY_THRESHOLD", code2_start)
    print(f"\nCODE2 Summary: {successful} processed, {failed} failed")
    print(f"CODE2 Time: {code2_time:.4f} seconds")
    print("=" * 70)

    return successful > 0


