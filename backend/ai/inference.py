import json
import os
import time
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from . import parameters as prmts
from . import model as Model


@torch.no_grad()
class RUN:
    def __init__(self, device: str = "cpu", debugging: bool = False):
        self.model_grid = Model.UNet(in_channels=3, num_classes=3, base_c=32).to(device)
        self.model_rgb = Model.UNet(in_channels=3, num_classes=3, base_c=32).to(device)
        self.device = device
        ckpt_grid = torch.load(prmts.default_path_model_grid, map_location=self.device)
        ckpt_rgb = torch.load(prmts.default_path_model_rgb, map_location=self.device)
        self.model_grid.load_state_dict(ckpt_grid["model_state"])
        self.model_rgb.load_state_dict(ckpt_rgb["model_state"])
        self.model_grid.eval()
        self.model_rgb.eval()

        self.debugging = debugging
        if self.debugging:
            self.path_to_debug = os.path.join("debugging", time.strftime("seg_%Y%m%d_%H%M%S"))
            os.makedirs(self.path_to_debug, exist_ok=True)
            with open(os.path.join(self.path_to_debug, "logs.txt"), mode="a+", encoding="utf-8") as f:
                print(f"Checkpoint path loaded for the grid: {prmts.default_path_model_grid}", file=f)
                print(f"Checkpoint path loaded for the RGB: {prmts.default_path_model_rgb}", file=f)

    def get_prediction(self, approach: int, image, mask, convert_to_RGB: bool = False):
        required_approach = self.require_int_and_rgb_array(
            i_name="approach",
            i_val=approach,
            arr_name="image",
            arr_val=image,
            mask_name="mask_grid",
            mask_value=mask,
        )

        if required_approach == "GRID":
            t0 = time.time()
            image_preprocessed, (Or_w, Or_H), (Crpd_w, Crpd_h), imgN, bbs_grid = self.image_preprocessing_grid(
                image, ctRGB=convert_to_RGB, mask=mask
            )
            prediction = self.model_grid(image_preprocessed)
            prediction_to_send_direct = prediction.detach().permute(0, 2, 3, 1).cpu().numpy().copy()[0]
            prediction_to_send = prediction_to_send_direct.argmax(axis=2)
            prediction_to_send[prediction_to_send < prmts.sensitivity] = 0
            inference_time = time.time() - t0

            prediction_resized = cv2.resize(prediction_to_send, dsize=(Crpd_h, Crpd_w), interpolation=cv2.INTER_NEAREST)
            polygons_cropped = self.extract_water_object_polygons_from_mask(mask=prediction_resized, min_area=50)
            polygons_original = self.polygons_from_crop_to_original(
                polygons_in_crop=polygons_cropped,
                crop_bbox_xyxy=bbs_grid,
                recomputing=True,
                orig_hw=(Or_H, Or_w),
            )
            if self.debugging:
                vis = self.overlay_polygons_with_labels(image_bgr=image, polygons_orig=polygons_original)
                cv2.imwrite(os.path.join(self.path_to_debug, "pred.png"), vis)

                np.save(os.path.join(self.path_to_debug, "exact_output_model.npy"), prediction_to_send)
                with open(os.path.join(self.path_to_debug, "logs.txt"), "a+") as f_logs:
                    print(f"Inference Time: {inference_time:.4f} seconds", file=f_logs)
                    print(f"Image Original Size: {(Or_w, Or_H)}", file=f_logs)
                    print(f"Cropped Image Size: {(Crpd_w, Crpd_h)}", file=f_logs)

                serializable = {key: [poly.tolist() for poly in poly_list] for key, poly_list in polygons_original.items()}
                with open(os.path.join(self.path_to_debug, "polygons_original.json"), "a+") as f_logs:
                    json.dump(serializable, f_logs, indent=2)

                self._plot_mtplisb(imgN, prediction_resized, vis, prediction_to_send_direct)

            return polygons_original

        t0 = time.time()
        image_preprocessed, (Or_w, Or_H) = self.image_preprocessing(image, ctRGB=convert_to_RGB)
        prediction = self.model_rgb(image_preprocessed)
        prediction_to_send_direct = prediction.detach().permute(0, 2, 3, 1).cpu().numpy().copy()[0]
        prediction_to_send = prediction_to_send_direct.argmax(axis=2)
        inference_time = time.time() - t0

        prediction_original_size = cv2.resize(prediction_to_send, dsize=(Or_H, Or_w), interpolation=cv2.INTER_NEAREST)
        polygons_original = self.extract_water_object_polygons_from_mask(mask=prediction_original_size, min_area=50)
        polygons_original = self.polygons_from_crop_to_original(
            polygons_in_crop=polygons_original, crop_bbox_xyxy=None, recomputing=False, orig_hw=(Or_H, Or_w)
        )

        if self.debugging:
            np.save(os.path.join(self.path_to_debug, "exact_output_model.npy"), prediction_to_send)
            with open(os.path.join(self.path_to_debug, "logs.txt"), "a+") as f_logs:
                print(f"Inference Time: {inference_time:.4f} seconds", file=f_logs)
                print(f"Image Original Size: {(Or_w, Or_H)}", file=f_logs)

            serializable = {key: [poly.tolist() for poly in poly_list] for key, poly_list in polygons_original.items()}
            with open(os.path.join(self.path_to_debug, "polygons_original.json"), "a+") as f_logs:
                json.dump(serializable, f_logs, indent=2)

            vis = self.overlay_polygons_with_labels(image_bgr=image, polygons_orig=polygons_original)
            cv2.imwrite(os.path.join(self.path_to_debug, "pred.png"), vis)

            self._plot_mtplisb(prediction_to_send, prediction_original_size, vis, prediction_to_send_direct)

        return polygons_original

    @staticmethod
    def apply_binary_mask_rgb(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != 2:
            raise ValueError(f"mask must be HxW (or HxWx1). Got {mask.shape}")
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"image_rgb must be HxWx3. Got {image_rgb.shape}")
        if mask.shape[:2] != image_rgb.shape[:2]:
            raise ValueError(f"mask and image must match spatial size. mask={mask.shape}, image={image_rgb.shape}")

        if mask.dtype == bool:
            m = mask.astype(np.uint8) * 255
        else:
            m = (mask > 0).astype(np.uint8) * 255

        return cv2.bitwise_and(image_rgb, image_rgb, mask=m)

    @staticmethod
    def crop_masked_rgb(masked_rgb, mask, pad: int = 0):
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != 2:
            raise ValueError(f"mask must be HxW, got {mask.shape}")
        if masked_rgb.ndim != 3 or masked_rgb.shape[2] != 3:
            raise ValueError(f"masked_rgb must be HxWx3, got {masked_rgb.shape}")
        if mask.shape[:2] != masked_rgb.shape[:2]:
            raise ValueError("mask and image must have the same HxW")

        m = (mask > 0)
        ys, xs = np.where(m)
        if xs.size == 0:
            return None, None

        H, W = mask.shape
        x0, x1 = xs.min(), xs.max() + 1
        y0, y1 = ys.min(), ys.max() + 1

        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(W, x1 + pad)
        y1 = min(H, y1 + pad)

        cropped = masked_rgb[y0:y1, x0:x1].copy()
        return cropped, (int(x0), int(y0), int(x1), int(y1))

    def _plot_mtplisb(self, prediction_to_send, prediction_original_size, vis, prediction_to_send_direct):
        plt.subplot(221)
        plt.imshow(prediction_to_send)
        plt.title("Original resized")
        plt.subplot(222)
        plt.imshow(prediction_original_size)
        plt.title("Original Original Size")
        plt.subplot(223)
        plt.imshow(vis)
        plt.title("Overlayed")
        plt.tight_layout()
        plt.savefig(os.path.join(self.path_to_debug, "mask_output_model.png"))
        plt.close()

        plt.subplot(131)
        plt.imshow(prediction_to_send_direct[:, :, 0])
        plt.title("BG")
        plt.subplot(132)
        plt.imshow(prediction_to_send_direct[:, :, 1])
        plt.title("W")
        plt.subplot(133)
        plt.imshow(prediction_to_send_direct[:, :, 2])
        plt.title("O")
        plt.tight_layout()
        plt.savefig(os.path.join(self.path_to_debug, "mask_output_model_maps.png"))
        plt.close()

    @staticmethod
    def filter_polygons_by_area(
        polygons: Dict[str, List[np.ndarray]],
        *,
        min_area: float = 0.0,
        max_area: Optional[float] = None,
        keep_largest: bool = False,
    ) -> Dict[str, List[np.ndarray]]:
        out: Dict[str, List[np.ndarray]] = {}
        for key, poly_list in polygons.items():
            if not poly_list:
                out[key] = []
                continue

            kept: List[Tuple[float, np.ndarray]] = []
            for poly in poly_list:
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
                    continue

                area = float(cv2.contourArea(pts.reshape(-1, 1, 2)))
                if area < min_area:
                    continue
                if max_area is not None and area > max_area:
                    continue

                kept.append((area, poly))

            if keep_largest and kept:
                kept.sort(key=lambda x: x[0], reverse=True)
                out[key] = [kept[0][1]]
            else:
                out[key] = [p for _, p in kept]

        return out

    @staticmethod
    def polygons_from_crop_to_original(
        polygons_in_crop: Dict[str, List[np.ndarray]],
        crop_bbox_xyxy: Tuple[int, int, int, int] or None,
        orig_hw: Tuple[int, int],
        *,
        clip: bool = True,
        recomputing: bool = True,
    ) -> Dict[str, List[np.ndarray]]:
        H, W = orig_hw
        x0 = y0 = x1 = y1 = None
        if crop_bbox_xyxy is not None:
            x0, y0, x1, y1 = crop_bbox_xyxy

        out: Dict[str, List[np.ndarray]] = {}
        for key, poly_list in polygons_in_crop.items():
            if not poly_list:
                out[key] = []
                continue

            new_list: List[np.ndarray] = []
            for poly in poly_list:
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim != 2 or pts.shape[1] != 2:
                    raise ValueError(f"{key}: each polygon must be Nx2, got {pts.shape}")
                if pts.shape[0] < 3:
                    continue

                if recomputing:
                    pts[:, 0] += float(x0)
                    pts[:, 1] += float(y0)

                if clip:
                    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
                    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

                new_list.append(np.round(pts).astype(np.int32))

            out[key] = new_list

        return out

    @staticmethod
    def extract_water_object_polygons_from_mask(
        mask: np.ndarray,
        *,
        water_label: int = 1,
        object_label: int = 2,
        external_only: bool = True,
        approx_epsilon_frac: float = 0.002,
        min_area: float = 20.0,
    ) -> Dict[str, List[np.ndarray]]:
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != 2:
            raise ValueError(f"mask must be HxW (or HxWx1), got {mask.shape}")

        mask_u8 = mask.astype(np.uint8)

        def _class_to_polys(lbl: int) -> List[np.ndarray]:
            bin_img = (mask_u8 == lbl).astype(np.uint8) * 255
            mode = cv2.RETR_EXTERNAL if external_only else cv2.RETR_CCOMP
            contours, _hier = cv2.findContours(bin_img, mode, cv2.CHAIN_APPROX_SIMPLE)

            polys: List[np.ndarray] = []
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area:
                    continue

                peri = float(cv2.arcLength(cnt, True))
                eps = max(1.0, approx_epsilon_frac * peri)
                approx = cv2.approxPolyDP(cnt, eps, True)

                poly = approx.reshape(-1, 2).astype(np.int32)
                if poly.shape[0] >= 3:
                    polys.append(poly)

            return polys

        return {
            "water_polygons": _class_to_polys(water_label),
            "object_polygons": _class_to_polys(object_label),
        }

    def image_preprocessing_grid(self, image, ctRGB, mask):
        if ctRGB:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        masked_rgb = self.apply_binary_mask_rgb(image, mask)
        cropped_rgb, bbox = self.crop_masked_rgb(masked_rgb, mask, pad=10)
        received_image_size = image.shape[:2]
        cropped_image_size = cropped_rgb.shape[:2]
        image = cv2.resize(cropped_rgb, (prmts.Model_input_dim, prmts.Model_input_dim))
        image_T = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_T = image_T.unsqueeze(0).to(self.device, non_blocking=True)
        return image_T, received_image_size, cropped_image_size, image, bbox

    def image_preprocessing(self, image, ctRGB):
        if ctRGB:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        received_image_size = image.shape[:2]
        image = cv2.resize(image, (prmts.Model_input_dim, prmts.Model_input_dim), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image = image.unsqueeze(0).to(self.device, non_blocking=True)
        return image, received_image_size

    @staticmethod
    def require_int_and_rgb_array(i_name, i_val, arr_name, arr_val, mask_name, mask_value):
        if type(i_val) is not int:
            raise TypeError(f"{i_name} must be int, got {type(i_val).__name__}: {i_val!r}")

        if i_val not in [0, 1]:
            raise TypeError(f"{i_name} must be either 1 or 2, got {type(i_val).__name__}: {i_val!r}")

        if not isinstance(arr_val, np.ndarray):
            raise TypeError(f"{arr_name} must be a numpy.ndarray, got {type(arr_val).__name__}: {arr_val!r}")

        if arr_val.ndim != 3:
            raise ValueError(f"{arr_name} must have 3 dimensions (H,W,3) or (3,H,W), got shape {arr_val.shape}")

        channels_last = (arr_val.shape[-1] == 3)
        channels_first = (arr_val.shape[0] == 3)

        if not (channels_last or channels_first):
            raise ValueError(
                f"{arr_name} must have 3 channels. Expected shape (H,W,3) or (3,H,W), got {arr_val.shape}"
            )

        bbs_activation = prmts.approaches[i_val]
        if bbs_activation == "GRID":
            if not isinstance(mask_value, np.ndarray):
                raise TypeError(f"{mask_name} must be a numpy.ndarray, got {type(mask_value).__name__}: {mask_value!r}")

            if mask_value is None:
                raise TypeError(f"{bbs_activation} selected but no grid mask provided.")

            if mask_value.ndim != 2:
                raise ValueError(f"{mask_name} must have 2 dimensions (H,W), got shape {mask_value.shape}")

        return bbs_activation

    @staticmethod
    def overlay_polygons_with_labels(
        image_bgr: np.ndarray,
        polygons_orig: Dict[str, List[np.ndarray]],
        *,
        label_text: bool = True,
        fill_alpha: float = 0.25,
        line_thickness: int = 2,
    ) -> np.ndarray:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"image_bgr must be HxWx3, got {image_bgr.shape}")

        img = image_bgr.copy()
        overlay = image_bgr.copy()

        def _poly_center(poly_xy: np.ndarray) -> Tuple[int, int]:
            c = poly_xy.mean(axis=0)
            return int(round(c[0])), int(round(c[1]))

        for key, polys in polygons_orig.items():
            if key not in prmts.styles:
                continue
            color = prmts.styles[key]["color"]
            name = prmts.styles[key]["name"]

            for poly in polys:
                pts = np.asarray(poly, dtype=np.int32)
                if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
                    continue

                cnt = pts.reshape(-1, 1, 2)

                if fill_alpha > 0:
                    cv2.fillPoly(overlay, [cnt], color)

                cv2.polylines(img, [cnt], isClosed=True, color=color, thickness=line_thickness)

                if label_text:
                    cx, cy = _poly_center(pts)
                    cv2.putText(
                        img,
                        name,
                        (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

        if fill_alpha > 0:
            img = cv2.addWeighted(overlay, fill_alpha, img, 1.0 - fill_alpha, 0)

        return img

