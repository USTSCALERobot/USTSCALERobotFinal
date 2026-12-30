#!/usr/bin/env python3
########################################################################
# Document: hailo_ocr_worker.py
# Project: SCALE Automated Vision System
# Description:
#   Persistent OCR worker process launched once per beltocr2.py run so
#   models stay warm in memory instead of restarting per chip/orientation.
#   Supports:
#     - backend="hailo": HailoInfer with ocr_det.hef + ocr.hef (no GStreamer)
#     - backend="cpu":   rapidocr-onnxruntime (PaddleOCR ONNX on CPU)
########################################################################

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROTOCOL_PREFIX = "@@OCR_JSON@@"


def _load_ocr_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path or not os.path.isfile(config_path):
        return {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"[ocr-worker] Warning: could not read {config_path}: {exc}", file=sys.stderr)
        return {}


def _sort_boxes_reading_order(
    crops: List[np.ndarray],
    boxes: List[List[int]],
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """Sort detected text boxes top-to-bottom, then left-to-right per line."""
    if len(boxes) <= 1:
        return crops, boxes

    items = list(zip(crops, boxes))
    # Sort primarily by y center, grouping boxes whose vertical centers overlap
    # within half the median box height into the same text line.
    heights = [max(1, b[3]) for b in boxes]
    line_tol = max(8.0, float(np.median(heights)) * 0.6)

    items.sort(key=lambda pair: (pair[1][1] + pair[1][3] / 2.0, pair[1][0]))
    lines: List[List[Tuple[np.ndarray, List[int]]]] = []
    for item in items:
        yc = item[1][1] + item[1][3] / 2.0
        if not lines:
            lines.append([item])
            continue
        prev_yc = np.mean([it[1][1] + it[1][3] / 2.0 for it in lines[-1]])
        if abs(yc - prev_yc) <= line_tol:
            lines[-1].append(item)
        else:
            lines.append([item])

    ordered: List[Tuple[np.ndarray, List[int]]] = []
    for line in lines:
        line.sort(key=lambda pair: pair[1][0])
        ordered.extend(line)

    sorted_crops = [c for c, _ in ordered]
    sorted_boxes = [b for _, b in ordered]
    return sorted_crops, sorted_boxes


class PersistentHailoPaddleOCR:
    """Loads Hailo ocr_det.hef and ocr.hef once and runs inference in Python."""

    def __init__(
        self,
        det_hef: str,
        rec_hef: str,
        hailo_apps_dir: str,
        config_path: Optional[str] = None,
        det_bin_thresh: Optional[float] = None,
        det_box_thresh: Optional[float] = None,
        det_unclip_ratio: Optional[float] = None,
        det_max_candidates: Optional[int] = None,
    ) -> None:
        if not os.path.isfile(det_hef):
            raise FileNotFoundError(f"Detection HEF not found: {det_hef}")
        if not os.path.isfile(rec_hef):
            raise FileNotFoundError(f"Recognition HEF not found: {rec_hef}")

        # Make hailo_apps and its standalone paddle_ocr helpers importable.
        apps_root = Path(hailo_apps_dir).resolve()
        standalone_dir = apps_root / "hailo_apps" / "python" / "standalone_apps" / "paddle_ocr"
        for p in (str(apps_root), str(standalone_dir)):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        from db_postprocess import DBPostProcess
        from hailo_apps.python.core.common.hailo_inference import HailoInfer
        from paddle_ocr_utils import (
            ocr_eval_postprocess,
            resize_heatmap_to_original,
            resize_with_padding,
            warp_to_rectangle,
        )

        self._ocr_eval_postprocess = ocr_eval_postprocess
        self._resize_heatmap_to_original = resize_heatmap_to_original
        self._resize_with_padding = resize_with_padding
        self._warp_to_rectangle = warp_to_rectangle

        cfg = _load_ocr_config(config_path)
        bin_thresh = (
            det_bin_thresh
            if det_bin_thresh is not None
            else float(cfg.get("det_bin_thresh", 0.3))
        )
        box_thresh = (
            det_box_thresh
            if det_box_thresh is not None
            else float(cfg.get("det_box_thresh", 0.15))
        )
        unclip_ratio = (
            det_unclip_ratio
            if det_unclip_ratio is not None
            else float(cfg.get("det_unclip_ratio", 3.0))
        )
        max_candidates = (
            det_max_candidates
            if det_max_candidates is not None
            else int(cfg.get("det_max_candidates", 100))
        )

        self.db_postprocess = DBPostProcess(
            thresh=bin_thresh,
            box_thresh=box_thresh,
            max_candidates=max_candidates,
            unclip_ratio=unclip_ratio,
        )

        self.detector = HailoInfer(det_hef, batch_size=1)
        self.recognizer = HailoInfer(rec_hef, batch_size=1, priority=1)

        det_shape = self.detector.get_input_shape()
        rec_shape = self.recognizer.get_input_shape()
        self.det_h, self.det_w = int(det_shape[0]), int(det_shape[1])
        self.rec_h, self.rec_w = int(rec_shape[0]), int(rec_shape[1])
        self.det_input_shape = [int(x) for x in det_shape]
        self.rec_input_shape = [int(x) for x in rec_shape]

    @staticmethod
    def _run_single(hailo_infer: Any, image_hwc: np.ndarray) -> np.ndarray:
        holder: Dict[str, Any] = {}
        done = threading.Event()

        def _callback(completion_info: Any, bindings_list: list) -> None:
            try:
                if completion_info.exception:
                    holder["error"] = completion_info.exception
                    return
                holder["output"] = np.array(
                    bindings_list[0].output().get_buffer(), copy=True
                )
            finally:
                done.set()

        job = hailo_infer.run([image_hwc], _callback)
        job.wait(10000)
        if not done.wait(timeout=10.0):
            raise RuntimeError("HailoInfer callback timed out")

        if "error" in holder:
            raise RuntimeError(f"HailoInfer execution failed: {holder['error']}")
        if "output" not in holder:
            raise RuntimeError("HailoInfer callback returned no output")
        return holder["output"]

    def _letterbox_for_detector(self, rgb: np.ndarray) -> np.ndarray:
        """Centered aspect-preserving letterbox matching resize_heatmap_to_original."""
        orig_h, orig_w = rgb.shape[:2]
        scale = min(self.det_w / orig_w, self.det_h / orig_h)
        new_w = max(1, int(orig_w * scale))
        new_h = max(1, int(orig_h * scale))
        x_offset = (self.det_w - new_w) // 2
        y_offset = (self.det_h - new_h) // 2

        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.det_h, self.det_w, 3), dtype=np.uint8)
        canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
        return canvas

    def _extract_crops(
        self, heatmap_raw: np.ndarray, rgb: np.ndarray
    ) -> Tuple[List[np.ndarray], List[List[int]]]:
        heatmap = heatmap_raw
        if heatmap.ndim == 4:
            heatmap = heatmap[0]
        if heatmap.ndim == 3:
            heatmap = heatmap[:, :, 0]

        orig_h, orig_w = rgb.shape[:2]
        heatmap_resized = self._resize_heatmap_to_original(
            heatmap,
            original_size=(orig_h, orig_w),
            model_w=self.det_w,
            model_h=self.det_h,
        )
        preds = {"maps": heatmap_resized[None, None, :, :]}
        boxes_batch = self.db_postprocess(preds, [(orig_h, orig_w, 1.0, 1.0)])
        boxes = boxes_batch[0]["points"]

        cropped_images: List[np.ndarray] = []
        boxes_location: List[List[int]] = []
        for raw_box in boxes:
            try:
                box = np.array(raw_box, dtype=np.int32)
                if box.shape != (4, 2):
                    continue
                box[:, 0] = np.clip(box[:, 0], 0, orig_w - 1)
                box[:, 1] = np.clip(box[:, 1], 0, orig_h - 1)

                x, y, w, h = cv2.boundingRect(box)
                if w < 2 or h < 2:
                    continue

                cropped = rgb[y : y + h, x : x + w].copy()
                if cropped.size == 0:
                    continue

                local_box = box.copy()
                local_box[:, 0] -= x
                local_box[:, 1] -= y

                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [local_box], 255)
                cropped = cv2.bitwise_and(cropped, cropped, mask=mask)

                poly_f = local_box.astype(np.float32)
                warp_w = int(np.linalg.norm(poly_f[0] - poly_f[1]))
                warp_h = int(np.linalg.norm(poly_f[0] - poly_f[3]))
                if warp_w >= 2 and warp_h >= 2:
                    rectified = self._warp_to_rectangle(cropped, local_box)
                else:
                    rectified = cropped

                if rectified is not None and rectified.size > 0:
                    cropped_images.append(rectified)
                    boxes_location.append([int(x), int(y), int(w), int(h)])
            except Exception as exc:
                print(f"[ocr-worker] Skipping malformed box: {exc}", file=sys.stderr)

        return _sort_boxes_reading_order(cropped_images, boxes_location)

    def infer(self, image_path: str) -> Dict[str, Any]:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        t_det_start = time.perf_counter()
        det_input = self._letterbox_for_detector(rgb)
        det_out = self._run_single(self.detector, det_input)
        crops, boxes = self._extract_crops(det_out, rgb)
        det_seconds = time.perf_counter() - t_det_start

        t_rec_start = time.perf_counter()
        texts: List[str] = []
        confidences: List[float] = []
        for crop in crops:
            rec_input = self._resize_with_padding(
                crop,
                target_height=self.rec_h,
                target_width=self.rec_w,
                pad_value=128,
            )
            rec_out = self._run_single(self.recognizer, rec_input)
            while rec_out.ndim > 2 and rec_out.shape[0] == 1:
                rec_out = rec_out[0]
            if rec_out.ndim == 3 and rec_out.shape[1] == 1:
                rec_out = rec_out[:, 0, :]

            decoded_text, conf = self._ocr_eval_postprocess(rec_out)[0]
            decoded_text = decoded_text.strip()
            if decoded_text:
                texts.append(decoded_text)
                confidences.append(float(conf))
        rec_seconds = time.perf_counter() - t_rec_start

        return {
            "status": "ok",
            "texts": texts,
            "confidences": confidences,
            "num_boxes": len(boxes),
            "det_seconds": det_seconds,
            "rec_seconds": rec_seconds,
            "infer_seconds": det_seconds + rec_seconds,
        }

    def close(self) -> None:
        for net in (getattr(self, "recognizer", None), getattr(self, "detector", None)):
            if net is not None:
                try:
                    net.close()
                except Exception as exc:
                    print(f"[ocr-worker] Warning during close(): {exc}", file=sys.stderr)


class PersistentCPUPaddleOCR:
    """Loads RapidOCR (PaddleOCR ONNX) once on CPU with angle classifier disabled."""

    def __init__(self, cpu_threads: Optional[int] = None) -> None:
        from rapidocr_onnxruntime import RapidOCR

        kwargs: Dict[str, Any] = {"use_cls": False}
        if cpu_threads is not None and cpu_threads > 0:
            kwargs["intra_op_num_threads"] = cpu_threads
        self.engine = RapidOCR(**kwargs)
        self.det_input_shape = None
        self.rec_input_shape = None

    def infer(self, image_path: str) -> Dict[str, Any]:
        t_start = time.perf_counter()
        result, elapse = self.engine(image_path)
        total = time.perf_counter() - t_start

        det_s = float(elapse[0]) if isinstance(elapse, (list, tuple)) and len(elapse) >= 1 else 0.0
        rec_s = float(elapse[-1]) if isinstance(elapse, (list, tuple)) and len(elapse) >= 2 else 0.0

        texts: List[str] = []
        confidences: List[float] = []
        for item in result or []:
            text = str(item[1]).strip()
            if text:
                texts.append(text)
                confidences.append(float(item[2]))

        return {
            "status": "ok",
            "texts": texts,
            "confidences": confidences,
            "num_boxes": len(result or []),
            "det_seconds": det_s,
            "rec_seconds": rec_s,
            "infer_seconds": total,
        }

    def close(self) -> None:
        return


def _emit(protocol_out: Any, payload: Dict[str, Any]) -> None:
    protocol_out.write("\n" + PROTOCOL_PREFIX + json.dumps(payload) + "\n")
    protocol_out.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent OCR worker process.")
    parser.add_argument(
        "--backend",
        choices=("hailo", "cpu"),
        default="hailo",
        help="OCR backend to keep loaded in memory.",
    )
    parser.add_argument(
        "--det-hef",
        default="/usr/local/hailo/resources/models/hailo8l/ocr_det.hef",
    )
    parser.add_argument(
        "--rec-hef",
        default="/usr/local/hailo/resources/models/hailo8l/ocr.hef",
    )
    parser.add_argument(
        "--hailo-apps-dir",
        default="/home/scalepi/hailo-apps",
    )
    parser.add_argument(
        "--config",
        default="/home/scalepi/hailo-apps/local_resources/ocr_config.json",
    )
    parser.add_argument("--det-bin-thresh", type=float, default=None)
    parser.add_argument("--det-box-thresh", type=float, default=None)
    parser.add_argument("--det-unclip-ratio", type=float, default=None)
    parser.add_argument("--det-max-candidates", type=int, default=None)
    parser.add_argument("--cpu-threads", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    # Reserve original stdout solely for framed protocol JSON messages so
    # library logs/warnings can never corrupt IPC.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr

    args = parse_args()
    init_started = time.perf_counter()
    engine: Any = None

    try:
        if args.backend == "hailo":
            engine = PersistentHailoPaddleOCR(
                det_hef=args.det_hef,
                rec_hef=args.rec_hef,
                hailo_apps_dir=args.hailo_apps_dir,
                config_path=args.config,
                det_bin_thresh=args.det_bin_thresh,
                det_box_thresh=args.det_box_thresh,
                det_unclip_ratio=args.det_unclip_ratio,
                det_max_candidates=args.det_max_candidates,
            )
        else:
            engine = PersistentCPUPaddleOCR(cpu_threads=args.cpu_threads)

        _emit(
            protocol_out,
            {
                "status": "ready",
                "backend": args.backend,
                "init_seconds": time.perf_counter() - init_started,
                "det_input_shape": engine.det_input_shape,
                "rec_input_shape": engine.rec_input_shape,
            },
        )
    except Exception as exc:
        _emit(protocol_out, {"status": "init_error", "error": repr(exc)})
        return 1

    try:
        while True:
            raw_line = sys.stdin.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                _emit(protocol_out, {"status": "error", "error": f"Invalid JSON: {exc}"})
                continue

            cmd = req.get("cmd")
            if cmd == "quit":
                _emit(protocol_out, {"status": "bye"})
                break
            if cmd == "infer":
                image_path = req.get("image_path")
                if not image_path:
                    _emit(protocol_out, {"status": "error", "error": "Missing image_path"})
                    continue
                try:
                    resp = engine.infer(image_path)
                except Exception as exc:
                    resp = {"status": "error", "error": repr(exc)}
                _emit(protocol_out, resp)
            else:
                _emit(protocol_out, {"status": "error", "error": f"Unknown cmd: {cmd}"})
    finally:
        if engine is not None:
            engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
