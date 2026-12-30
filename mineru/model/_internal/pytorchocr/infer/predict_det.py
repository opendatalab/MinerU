# Copyright (c) Opendatalab. All rights reserved.
from collections import deque
import sys
from contextlib import closing
from typing import Any

import numpy as np
import time
import torch
from packaging.version import Version
from tqdm import tqdm
from ..base_ocr_v20 import BaseOCRV20
from . import pytorchocr_utility as utility
from ..data import create_operators
from ....ocr.batching import detection_batches, prepare_batches
from ....runtime.execution import basic_model_lock
from ..postprocess import build_post_process

_DetItem = tuple[int, np.ndarray, np.ndarray, tuple[int, ...]]
_DetBoxes = np.ndarray | list[np.ndarray]


class TextDetector(BaseOCRV20):
    _manages_basic_lock = True

    def __init__(self, args, **kwargs):
        self.args = args
        self.det_algorithm = args.det_algorithm
        self.device = args.device
        pre_process_list = [{
            'DetResizeForTest': {
                'limit_side_len': args.det_limit_side_len,
                'limit_type': args.det_limit_type,
                'max_side_limit': args.det_max_side_limit,
            }
        }, {
            'NormalizeImage': {
                'std': [0.229, 0.224, 0.225],
                'mean': [0.485, 0.456, 0.406],
                'scale': '1./255.',
                'order': 'hwc'
            }
        }]
        postprocess_params = {}
        if self.det_algorithm == "DB":
            postprocess_params['name'] = 'DBPostProcess'
            postprocess_params["thresh"] = args.det_db_thresh
            postprocess_params["box_thresh"] = args.det_db_box_thresh
            postprocess_params["max_candidates"] = 1000
            postprocess_params["unclip_ratio"] = args.det_db_unclip_ratio
            postprocess_params["use_dilation"] = args.use_dilation
            postprocess_params["score_mode"] = args.det_db_score_mode
            postprocess_params["box_type"] = args.det_box_type
        elif self.det_algorithm == "DB++":
            postprocess_params['name'] = 'DBPostProcess'
            postprocess_params["thresh"] = args.det_db_thresh
            postprocess_params["box_thresh"] = args.det_db_box_thresh
            postprocess_params["max_candidates"] = 1000
            postprocess_params["unclip_ratio"] = args.det_db_unclip_ratio
            postprocess_params["use_dilation"] = args.use_dilation
            postprocess_params["score_mode"] = args.det_db_score_mode
            postprocess_params["box_type"] = args.det_box_type
            pre_process_list[1] = {
                'NormalizeImage': {
                    'std': [1.0, 1.0, 1.0],
                    'mean':
                        [0.48109378172549, 0.45752457890196, 0.40787054090196],
                    'scale': '1./255.',
                    'order': 'hwc'
                }
            }
        elif self.det_algorithm == "EAST":
            postprocess_params['name'] = 'EASTPostProcess'
            postprocess_params["score_thresh"] = args.det_east_score_thresh
            postprocess_params["cover_thresh"] = args.det_east_cover_thresh
            postprocess_params["nms_thresh"] = args.det_east_nms_thresh
        elif self.det_algorithm == "SAST":
            pre_process_list[0] = {
                'DetResizeForTest': {
                    'resize_long': args.det_limit_side_len
                }
            }
            postprocess_params['name'] = 'SASTPostProcess'
            postprocess_params["score_thresh"] = args.det_sast_score_thresh
            postprocess_params["nms_thresh"] = args.det_sast_nms_thresh
            self.det_sast_polygon = args.det_sast_polygon
            if self.det_sast_polygon:
                postprocess_params["sample_pts_num"] = 6
                postprocess_params["expand_scale"] = 1.2
                postprocess_params["shrink_ratio_of_width"] = 0.2
            else:
                postprocess_params["sample_pts_num"] = 2
                postprocess_params["expand_scale"] = 1.0
                postprocess_params["shrink_ratio_of_width"] = 0.3
        elif self.det_algorithm == "PSE":
            postprocess_params['name'] = 'PSEPostProcess'
            postprocess_params["thresh"] = args.det_pse_thresh
            postprocess_params["box_thresh"] = args.det_pse_box_thresh
            postprocess_params["min_area"] = args.det_pse_min_area
            postprocess_params["box_type"] = args.det_pse_box_type
            postprocess_params["scale"] = args.det_pse_scale
            self.det_pse_box_type = args.det_pse_box_type
        elif self.det_algorithm == "FCE":
            pre_process_list[0] = {
                'DetResizeForTest': {
                    'rescale_img': [1080, 736]
                }
            }
            postprocess_params['name'] = 'FCEPostProcess'
            postprocess_params["scales"] = args.scales
            postprocess_params["alpha"] = args.alpha
            postprocess_params["beta"] = args.beta
            postprocess_params["fourier_degree"] = args.fourier_degree
            postprocess_params["box_type"] = args.det_fce_box_type
        else:
            print("unknown det_algorithm:{}".format(self.det_algorithm))
            sys.exit(0)

        self.resize_op, self.normalize_op = create_operators(pre_process_list)
        self.postprocess_op = build_post_process(postprocess_params)

        self.weights_path = args.det_model_path
        self.yaml_path = args.det_yaml_path
        network_config = utility.get_arch_config(self.weights_path)
        super(TextDetector, self).__init__(network_config, **kwargs)
        self.load_pytorch_weights(self.weights_path)
        self.net.eval()
        use_mps_det_fp16 = False
        if str(self.device).partition(":")[0] == "mps" and network_config.get("Head", {}).get("mode") == "ppocrv6":
            # Torch 2.14 前最近邻上采样等算子仍按形状建图，混合尺寸首轮保留 CPU 路径。
            if Version(torch.__version__) < Version("2.14"):
                self.device = "cpu"
            else:
                from ..modeling.det_mps import can_use_mps_det_fp16, prepare_mps_detector

                # 严格加载原始权重后，在 CPU 上一次性融合并重排，再随网络迁移到 MPS。
                prepare_mps_detector(self.net)
                use_mps_det_fp16 = can_use_mps_det_fp16(self.net)
        # 未融合 BN 的 tiny/seal det 统计值可能超出 fp16 范围，仅在完成 BN 融合且参数范围安全时启用 MPS FP16。
        self._apply_inference_precision(
            self.device,
            precision_override=None if use_mps_det_fp16 else "fp32",
        )
        self._mps_u8_norm_params: torch.Tensor | None = None
        if (
            self.ocr_inference_dtype == torch.float16
            and str(self.device).partition(":")[0] == "mps"
            and getattr(self.resize_op, "resize_type", None) == 0
            and hasattr(self.normalize_op, "scale")
            and hasattr(self.normalize_op, "mean")
        ):
            scale_vals = np.asarray(self.normalize_op.scale, dtype=np.float32).reshape(-1)
            mean_vals = np.asarray(self.normalize_op.mean, dtype=np.float32).reshape(-1)
            if scale_vals.size == 3 and mean_vals.size == 3:
                self._mps_u8_norm_params = torch.tensor(
                    [*scale_vals.tolist(), *mean_vals.tolist()],
                    device=self.device,
                    dtype=torch.float32,
                )
        for module in self.net.modules():
            if hasattr(module, 'rep'):
                module.rep()

    def _preprocess_det_image(self, img):
        """执行 OCR-det 单图预处理，并保留后处理需要的原始尺寸信息。"""
        if (
            self._mps_u8_norm_params is not None
            and isinstance(img, np.ndarray)
            and img.dtype == np.uint8
            and img.ndim == 3
            and img.shape[2] == 3
            and img.shape[0] > 0
            and img.shape[1] > 0
        ):
            # MPS FP16 路径：用 Torch uint8 双线性缩放，留待 GPU Metal 内核一次完成归一化与 CHW 转换。
            src_h, src_w = img.shape[:2]
            resize_h, resize_w = self.resize_op.output_size(src_h, src_w)
            if resize_h == src_h and resize_w == src_w:
                resized_u8 = np.ascontiguousarray(img)
            else:
                arr = np.ascontiguousarray(img)
                if not arr.flags.writeable:
                    arr = arr.copy()
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                resized = torch.nn.functional.interpolate(
                    tensor, size=(resize_h, resize_w), mode="bilinear", align_corners=False
                )
                resized_u8 = resized.squeeze(0).permute(1, 2, 0).numpy()
            shape = np.array([src_h, src_w, resize_h / float(src_h), resize_w / float(src_w)])
            return resized_u8, shape, img.shape
        data = self.resize_op({"image": img})
        if data is None or data["image"] is None:
            return None
        return self.normalize_op.to_chw(data["image"]), data["shape"], img.shape

    def _run_det_forward(self, batch_tensor: np.ndarray, *, non_blocking: bool = False) -> Any:
        """将预处理批次送入推理设备（MPS FP16 路径支持 uint8 直接在 GPU 归一化）并执行前向。"""
        with torch.inference_mode():
            if batch_tensor.dtype == np.uint8 and self._mps_u8_norm_params is not None:
                from ..modeling.det_mps import normalize_hwc_u8_to_chw_f16

                u8_gpu = torch.from_numpy(batch_tensor).to(self.device, non_blocking=non_blocking)
                inp = normalize_hwc_u8_to_chw_f16(u8_gpu, self._mps_u8_norm_params)
            else:
                inp = torch.from_numpy(batch_tensor).to(self.device, non_blocking=non_blocking)
                inp = self._to_inference_dtype(inp)
            return self.net(inp)

    def _should_only_clip_det_res(self):
        if self.det_algorithm == "SAST" and getattr(self, "det_sast_polygon", False):
            return True
        if self.det_algorithm in ["DB", "DB++", "PSE", "FCE"]:
            return getattr(self.postprocess_op, "box_type", "quad") == "poly"
        return False

    def _filter_det_res(self, dt_boxes, image_shape):
        if self._should_only_clip_det_res():
            return self.filter_tag_det_res_only_clip(dt_boxes, image_shape)
        return self.filter_tag_det_res(dt_boxes, image_shape)

    def _build_det_preds(self, outputs):
        """将 OCR-det 模型输出统一转换为后处理需要的 float32 numpy 结构。"""
        preds = {}
        if self.det_algorithm == "EAST":
            preds['f_geo'] = outputs['f_geo'].float().cpu().numpy()
            preds['f_score'] = outputs['f_score'].float().cpu().numpy()
        elif self.det_algorithm == 'SAST':
            preds['f_border'] = outputs['f_border'].float().cpu().numpy()
            preds['f_score'] = outputs['f_score'].float().cpu().numpy()
            preds['f_tco'] = outputs['f_tco'].float().cpu().numpy()
            preds['f_tvo'] = outputs['f_tvo'].float().cpu().numpy()
        elif self.det_algorithm in ['DB', 'PSE', 'DB++']:
            preds['maps'] = outputs['maps'].float().cpu().numpy()
        elif self.det_algorithm == 'FCE':
            for i, (_k, output) in enumerate(outputs.items()):
                preds['level_{}'.format(i)] = output.float().cpu().numpy()
        else:
            raise NotImplementedError
        return preds

    def _postprocess_det_batch(
        self,
        preds: dict[str, np.ndarray],
        batch_shapes: np.ndarray,
        batch_items: list[_DetItem],
        recovered_boxes: dict[int, np.ndarray | None] | None,
    ) -> list[_DetBoxes]:
        """对完整 batch 执行一次 OCR-det 后处理，再逐张裁剪过滤检测框。"""
        post_results = self.postprocess_op(preds, batch_shapes)
        batch_results = []
        for position, (post_result, item) in enumerate(zip(post_results, batch_items, strict=True)):
            index, _, _, ori_shape = item
            dt_boxes = post_result['points']
            dt_boxes = self._filter_det_res(dt_boxes, ori_shape)
            if recovered_boxes is not None and index in recovered_boxes and len(dt_boxes) == 0:
                boxes = self.postprocess_op.rescore_empty(preds["maps"][position, 0], ori_shape[:2])
                if boxes is not None:
                    recovered_boxes[index] = self._filter_det_res(boxes, ori_shape)
            batch_results.append(dt_boxes)
        return batch_results

    def _batch_process_preprocessed(
        self, batch_items: list[_DetItem], recovered_boxes: dict[int, np.ndarray | None] | None = None
    ) -> tuple[list[tuple[_DetBoxes, float]], float]:
        """对已经完成预处理且形状一致的图片执行批量推理。"""
        starttime = time.time()
        if not batch_items:
            return [], 0

        batch_data = [item[1] for item in batch_items]
        batch_shapes = [item[2] for item in batch_items]

        try:
            batch_tensor = np.ascontiguousarray(np.stack(batch_data, axis=0))
            batch_shapes = np.stack(batch_shapes, axis=0)
        except Exception:
            batch_results = []
            for item in batch_items:
                _, img_processed, shape_list, _ = item
                single_tensor = np.expand_dims(np.ascontiguousarray(img_processed), axis=0)
                single_shape = np.expand_dims(shape_list, axis=0)
                with basic_model_lock("det"):
                    outputs = self._run_det_forward(single_tensor)
                    preds = self._build_det_preds(outputs)
                dt_boxes = self._postprocess_det_batch(preds, single_shape, [item], recovered_boxes)[0]
                batch_results.append((dt_boxes, 0))
            return batch_results, time.time() - starttime

        with basic_model_lock("det"):
            outputs = self._run_det_forward(batch_tensor)
            preds = self._build_det_preds(outputs)

        dt_boxes_batch = self._postprocess_det_batch(preds, batch_shapes, batch_items, recovered_boxes)
        total_elapse = time.time() - starttime
        batch_elapse = total_elapse / len(batch_items)
        batch_results = [(dt_boxes, batch_elapse) for dt_boxes in dt_boxes_batch]
        return batch_results, total_elapse

    def _batch_process_same_size(self, img_list):
        """
            对相同尺寸的图像进行批处理

            Args:
                img_list: 相同尺寸的图像列表

            Returns:
                batch_results: 批处理结果列表
                total_elapse: 总耗时
            """
        starttime = time.time()
        batch_items = []
        for index, img in enumerate(img_list):
            preprocessed = self._preprocess_det_image(img)
            if preprocessed is None:
                return [(None, 0) for _ in img_list], 0
            img_processed, shape_list, ori_shape = preprocessed
            batch_items.append((index, img_processed, shape_list, ori_shape))

        batch_results, _elapsed = self._batch_process_preprocessed(batch_items)
        return batch_results, time.time() - starttime

    def batch_predict(
        self,
        img_list: list[np.ndarray],
        max_batch_size: int = 8,
        tqdm_enable: bool = False,
        tqdm_desc: str = "OCR-det Predict",
        tqdm_progress_bar: tqdm | None = None,
        *,
        recovered_boxes: dict[int, np.ndarray | None] | None = None,
    ) -> list[tuple[_DetBoxes | None, float]]:
        """
        批处理预测方法，支持多张图像同时检测

        Args:
            img_list: 图像列表
            max_batch_size: 最大批处理大小
            tqdm_enable: 是否显示内部 OCR-det 进度条
            tqdm_desc: 内部 OCR-det 进度条描述
            tqdm_progress_bar: 外部复用进度条，传入时不在本方法内关闭
            recovered_boxes: 仅复核字典中的原图索引，补检框单独回填，不改变主批次

        Returns:
            batch_results: 批处理结果列表，每个元素为(dt_boxes, elapse)
        """
        if not img_list:
            return []

        progress_bar = tqdm_progress_bar
        should_close_progress = False
        if progress_bar is None:
            progress_bar = tqdm(total=len(img_list), desc=tqdm_desc, disable=not tqdm_enable)
            should_close_progress = True

        max_batch_size = max(1, int(max_batch_size))
        batch_results = [(None, 0)] * len(img_list)

        def prepare(indices: list[int]) -> list[_DetItem]:
            """仅在 CPU 线程做缩放与归一化，原图索引用于回填和补检。"""
            items = []
            for index in indices:
                data = self._preprocess_det_image(img_list[index])
                if data is not None:
                    items.append((index, *data))
            return items

        # 保留已派发桶的 batch_tensor 引用直至 drain_one 完成 .cpu() 同步，避免 MPS non_blocking 拷入期间释放宿主内存。
        pending: deque[tuple[list[int], list[_DetItem], np.ndarray, np.ndarray, Any, float]] = deque()
        max_in_flight = 3

        def drain_one() -> None:
            """回读最早派发的 GPU 输出并执行 DB 后处理，与后续桶的前向计算重叠。"""
            p_indices, p_items, p_batch_tensor, p_shapes, p_outputs, p_start = pending.popleft()
            with basic_model_lock("det"):
                preds = self._build_det_preds(p_outputs)
            del p_batch_tensor
            dt_boxes_batch = self._postprocess_det_batch(preds, p_shapes, p_items, recovered_boxes)
            batch_elapse = (time.time() - p_start) / len(p_items)
            for item, dt_boxes in zip(p_items, dt_boxes_batch, strict=True):
                batch_results[item[0]] = (dt_boxes, batch_elapse)
            progress_bar.update(len(p_indices))

        try:
            groups = detection_batches(img_list, max_batch_size, self.resize_op.output_size)
            prefetch = str(self.device).partition(":")[0] in {"cuda", "mps"}
            with closing(prepare_batches(groups, prepare, prefetch=prefetch)) as prepared:
                for indices, items in zip(groups, prepared, strict=True):
                    if not prefetch or not items:
                        while pending:
                            drain_one()
                        results, _ = self._batch_process_preprocessed(items, recovered_boxes)
                        for item, result in zip(items, results, strict=True):
                            batch_results[item[0]] = result
                        progress_bar.update(len(indices))
                        continue
                    try:
                        batch_tensor = np.ascontiguousarray(np.stack([item[1] for item in items], axis=0))
                        batch_shapes = np.stack([item[2] for item in items], axis=0)
                    except Exception:
                        while pending:
                            drain_one()
                        results, _ = self._batch_process_preprocessed(items, recovered_boxes)
                        for item, result in zip(items, results, strict=True):
                            batch_results[item[0]] = result
                        progress_bar.update(len(indices))
                        continue
                    start_time = time.time()
                    with basic_model_lock("det"):
                        outputs = self._run_det_forward(batch_tensor, non_blocking=True)
                    pending.append((indices, items, batch_tensor, batch_shapes, outputs, start_time))
                    if len(pending) >= max_in_flight:
                        drain_one()
                while pending:
                    drain_one()
        finally:
            if pending:
                if str(self.device).partition(":")[0] == "mps" and torch.backends.mps.is_available():
                    with basic_model_lock("det"):
                        torch.mps.synchronize()
                pending.clear()
            if should_close_progress:
                progress_bar.close()

        return batch_results

    def order_points_clockwise(self, pts):
        """
        reference from: https://github.com/jrosebr1/imutils/blob/master/imutils/perspective.py
        # sort the points based on their x-coordinates
        """
        xSorted = pts[np.argsort(pts[:, 0]), :]

        # grab the left-most and right-most points from the sorted
        # x-roodinate points
        leftMost = xSorted[:2, :]
        rightMost = xSorted[2:, :]

        # now, sort the left-most coordinates according to their
        # y-coordinates so we can grab the top-left and bottom-left
        # points, respectively
        leftMost = leftMost[np.argsort(leftMost[:, 1]), :]
        (tl, bl) = leftMost

        rightMost = rightMost[np.argsort(rightMost[:, 1]), :]
        (tr, br) = rightMost

        rect = np.array([tl, tr, br, bl], dtype="float32")
        return rect

    def clip_det_res(self, points, img_height, img_width):
        for pno in range(points.shape[0]):
            points[pno, 0] = int(min(max(points[pno, 0], 0), img_width - 1))
            points[pno, 1] = int(min(max(points[pno, 1], 0), img_height - 1))
        return points

    def filter_tag_det_res(self, dt_boxes, image_shape):
        img_height, img_width = image_shape[0:2]
        dt_boxes_new = []
        for box in dt_boxes:
            box = self.order_points_clockwise(box)
            box = self.clip_det_res(box, img_height, img_width)
            rect_width = int(np.linalg.norm(box[0] - box[1]))
            rect_height = int(np.linalg.norm(box[0] - box[3]))
            if rect_width <= 3 or rect_height <= 3:
                continue
            dt_boxes_new.append(box)
        dt_boxes = np.array(dt_boxes_new)
        return dt_boxes

    def filter_tag_det_res_only_clip(self, dt_boxes, image_shape):
        img_height, img_width = image_shape[0:2]
        dt_boxes_new = []
        for box in dt_boxes:
            box = np.array(box)
            box = self.clip_det_res(box, img_height, img_width)
            dt_boxes_new.append(box)
        # Polygon detectors may emit a variable number of points per box,
        # so this path must preserve a ragged outer container.
        return dt_boxes_new

    def __call__(self, img):
        preprocessed = self._preprocess_det_image(img)
        if preprocessed is None:
            return None, 0
        img_processed, shape_list, ori_shape = preprocessed
        batch_results, _elapsed = self._batch_process_preprocessed(
            [(0, img_processed, shape_list, ori_shape)]
        )
        return batch_results[0]
