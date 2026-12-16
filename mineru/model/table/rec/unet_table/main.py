# Copyright (c) Opendatalab. All rights reserved.
import html
import logging
import time
import traceback
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from docvortex.assets import calculate_contrast
from docvortex.image import gray_image
from loguru import logger

from .....types import BBox
from ....ocr.image import rgb_to_bgr
from ....registry import small_model_repo
from ..cell_ocr import recognize_lines, side_image, text_lines
from ..cell_symbols import SymbolCell, recover_cell_symbols
from .table_recover import TableRecover
from .table_structure_unet import TSRUnet
from .utils import InputType, LoadImage
from .utils_table_recover import (
    box_4_2_poly_to_box_4_1,
    gather_ocr_list_by_row,
    match_ocr_cell,
    plot_html_table,
    sorted_ocr_boxes,
)

BLANK_CELL_REC_DROP_TEXTS = {
    "1",
    "一",
    "—",
    "口",
    "■",
    "（204号",
    "（20",
    "（2",
    "（2号",
    "（20号",
    "号",
    "（204",
}


@dataclass
class WiredTableInput:
    model_path: str
    small_backend: str | None = None
    device: str = "cpu"


@dataclass
class WiredTableOutput:
    pred_html: Optional[str] = None
    cell_bboxes: Optional[np.ndarray] = None
    logic_points: Optional[np.ndarray] = None
    elapse: Optional[float] = None


class WiredTableRecognition:
    def __init__(self, config: WiredTableInput, ocr_engine: Any = None):
        self.table_structure = TSRUnet(asdict(config))
        self.load_img = LoadImage()
        self.table_recover = TableRecover()
        self.ocr_engine = ocr_engine

    def __call__(
        self,
        img: InputType,
        ocr_result: list[list[Any]] | None = None,
        *,
        atomic_token_indices: frozenset[int] = frozenset(),
        image_boxes: dict[int, BBox] | None = None,
        structure: tuple[np.ndarray, np.ndarray] | None = None,
        **kwargs: Any,
    ) -> WiredTableOutput:
        """恢复有线表格结构，并在匹配时保持指定图片和公式 token 完整。"""
        s = time.perf_counter()
        need_ocr = True
        col_threshold = 15
        row_threshold = 10
        if kwargs:
            need_ocr = kwargs.get("need_ocr", True)
            col_threshold = kwargs.get("col_threshold", 15)
            row_threshold = kwargs.get("row_threshold", 10)
        img = self.load_img(img)
        polygons, rotated_polygons = structure if structure is not None else self.table_structure(img, **kwargs)
        if polygons is None:
            # logging.warning("polygons is None.")
            return WiredTableOutput("", None, None, 0.0)

        try:
            table_res, logi_points = self.table_recover(rotated_polygons, row_threshold, col_threshold)
            # 将坐标由逆时针转为顺时针方向，后续处理与无线表格对齐
            polygons[:, 1, :], polygons[:, 3, :] = (
                polygons[:, 3, :].copy(),
                polygons[:, 1, :].copy(),
            )
            if not need_ocr:
                sorted_polygons, idx_list = sorted_ocr_boxes([box_4_2_poly_to_box_4_1(box) for box in polygons])
                return WiredTableOutput(
                    "",
                    sorted_polygons,
                    logi_points[idx_list],
                    time.perf_counter() - s,
                )
            cell_box_det_map, unmatched = match_ocr_cell(ocr_result, polygons, atomic_token_indices=atomic_token_indices)
            # 如果有识别框没有ocr结果，直接进行rec补充
            cell_box_det_map = self.fill_blank_rec(img, polygons, cell_box_det_map)
            if unmatched and not atomic_token_indices and self.ocr_engine is not None:
                self._recover_cross_cell_text(img, polygons, ocr_result, unmatched, cell_box_det_map)
            # 转换为中间格式，修正识别框坐标,将物理识别框，逻辑识别框，ocr识别框整合为dict，方便后续处理
            t_rec_ocr_list = self.transform_res(cell_box_det_map, polygons, logi_points)
            if image_boxes:
                # match_ocr_cell 对原子对象保留原三元组，按身份关联，避免同图多次出现时串格。
                objects = {id(ocr_result[i]): image_boxes.get(i) for i in atomic_token_indices}
                for cell in t_rec_ocr_list:
                    items = cell_box_det_map[cell["cell_idx"]]
                    local = {i: objects[id(item)] for i, item in enumerate(items) if id(item) in objects}
                    if local:
                        cell["side_image"] = side_image([box for box, _ in cell["t_ocr_res"]], local)
            # 将每个单元格中的ocr识别结果排序和同行合并，输出的html能完整保留文字的换行格式
            t_rec_ocr_list = self.sort_and_gather_ocr_res(t_rec_ocr_list)

            cell_box_det_map = {
                t_box_ocr["cell_idx"]: [ocr_box_and_text[1] for ocr_box_and_text in t_box_ocr["t_ocr_res"]]
                for t_box_ocr in t_rec_ocr_list
            }
            if not atomic_token_indices and ocr_result:
                bounds = polygons[:, [0, 2]].reshape(-1, 4)
                simple = {
                    i: SymbolCell(row, col, "".join(cell_box_det_map.get(i, ())), bounds[i])
                    for i, (row, last_row, col, last_col) in enumerate(logi_points)
                    if row == last_row and col == last_col
                }
                heights = [abs(float(q[2][1] - q[0][1])) for q, text, _ in ocr_result if len(text) > 1]
                text_height = float(np.median(heights)) if len(heights) >= 3 else None
                for i, text in recover_cell_symbols(img, simple, text_height).items():
                    cell_box_det_map[i] = [text]
            pred_html = plot_html_table(logi_points, cell_box_det_map, polygons)
            polygons = np.array(polygons).reshape(-1, 8)
            logi_points = np.array(logi_points)
            elapse = time.perf_counter() - s

        except Exception:
            logging.warning(traceback.format_exc())
            return WiredTableOutput("", None, None, 0.0)
        return WiredTableOutput(pred_html, polygons, logi_points, elapse)

    def _recover_cross_cell_text(
        self,
        image: np.ndarray,
        polygons: np.ndarray,
        tokens: list[list[Any]],
        unmatched: list[list[Any]],
        cells: dict[int, list[list[Any]]],
    ) -> None:
        """漏配框覆盖同一行多个格时，只有逐格结果能拼回整段文字才补入空格。"""
        bounds = polygons[:, [0, 2]].reshape(-1, 4)
        cx, cy = ((bounds[:, :2] + bounds[:, 2:]) / 2).T
        heights = [abs(float(q[2][1] - q[0][1])) for q, _, _ in tokens]
        height = float(np.median(heights)) if len(heights) >= 3 else None
        grey = gray_image(image, color_order="bgr")
        for quad, text, _ in unmatched:
            points = np.asarray(quad).reshape(-1, 2)
            left, top = points.min(0)
            right, bottom = points.max(0)
            indices = np.flatnonzero((cx >= left) & (cx <= right) & (cy >= top) & (cy <= bottom))
            if len(indices) < 2 or bounds[indices, 1].max() >= bounds[indices, 3].min():
                continue
            indices = indices[np.argsort(cx[indices], kind="stable")]
            blanks = [i for i in indices if not any(word[1].strip() for word in cells.get(i, []))]
            lines = [list(text_lines(grey, bounds[i], height)) for i in blanks]
            if not lines or any(len(line) != 1 for line in lines):
                continue
            results = recognize_lines(image, [line[0] for line in lines], self.ocr_engine)
            if not results or not all(s and score >= 0.6 for s, score in results):
                continue
            extra = {i: [[polygons[i], s, score]] for i, (s, score) in zip(blanks, results, strict=True)}
            whole = "".join(word[1] for i in indices for word in extra.get(i, cells.get(i, [])))
            if "".join(whole.split()) == "".join(text.split()):
                cells.update(extra)

    def transform_res(
        self,
        cell_box_det_map: Dict[int, List[any]],
        polygons: np.ndarray,
        logi_points: List[np.ndarray],
    ) -> List[Dict[str, any]]:
        res = []
        for i in range(len(polygons)):
            ocr_res_list = cell_box_det_map.get(i)
            if not ocr_res_list:
                continue
            xmin = min([ocr_box[0][0][0] for ocr_box in ocr_res_list])
            ymin = min([ocr_box[0][0][1] for ocr_box in ocr_res_list])
            xmax = max([ocr_box[0][2][0] for ocr_box in ocr_res_list])
            ymax = max([ocr_box[0][2][1] for ocr_box in ocr_res_list])
            dict_res = {
                # 物理 cell 的原始下标，用于按完整结构回填空单元格
                "cell_idx": i,
                # xmin,xmax,ymin,ymax
                "t_box": [xmin, ymin, xmax, ymax],
                # row_start,row_end,col_start,col_end
                "t_logic_box": logi_points[i].tolist(),
                # [[xmin,xmax,ymin,ymax], text]
                "t_ocr_res": [[box_4_2_poly_to_box_4_1(ocr_det[0]), ocr_det[1]] for ocr_det in ocr_res_list],
            }
            res.append(dict_res)
        return res

    def sort_and_gather_ocr_res(self, res: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """先对文字排序并合并同行片段，再将独立图片放到段落前或后。"""
        for cell in res:
            items = cell["t_ocr_res"]
            side = cell.pop("side_image", None)
            if side:
                picture = items.pop(side[0])
            _, sorted_idx = sorted_ocr_boxes([item[0] for item in items], threhold=0.3)
            lines = gather_ocr_list_by_row([items[i] for i in sorted_idx], threhold=0.3)
            if side:
                lines.insert(0 if side[1] == "left" else len(lines), picture)
            cell["t_ocr_res"] = lines
        return res

    @staticmethod
    def _should_drop_blank_cell_rec_result(text: str, score: object) -> bool:
        """判断空单元格二次 OCR-rec 结果是否应作为噪声过滤。"""
        try:
            if float(score) < 0.6:
                return True
        except (TypeError, ValueError):
            return True

        normalized_text = "" if text is None else str(text).strip()
        return not normalized_text or normalized_text in BLANK_CELL_REC_DROP_TEXTS

    def fill_blank_rec(
        self,
        img: np.ndarray,
        sorted_polygons: np.ndarray,
        cell_box_map: Dict[int, List[str]],
    ) -> Dict[int, List[Any]]:
        """找到poly对应为空的框，尝试将直接将poly框直接送到识别中"""
        bgr_img = rgb_to_bgr(img)
        img_crop_info_list = []
        img_crop_list = []
        for i in range(sorted_polygons.shape[0]):
            if cell_box_map.get(i):
                continue
            box = sorted_polygons[i]
            if self.ocr_engine is None:
                logger.warning(f"No OCR engine provided for box {i}: {box}")
                continue
            # 从img中截取对应的区域
            x1, y1, x2, y2 = int(box[0][0]) + 1, int(box[0][1]) + 1, int(box[2][0]) - 1, int(box[2][1]) - 1
            if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0:
                # logger.warning(f"Invalid box coordinates: {x1, y1, x2, y2}")
                continue
            # 判断长宽比
            if (x2 - x1) / (y2 - y1) > 20 or (y2 - y1) / (x2 - x1) > 20:
                # logger.warning(f"Box {i} has invalid aspect ratio: {x1, y1, x2, y2}")
                continue
            img_crop = bgr_img[int(y1) : int(y2), int(x1) : int(x2)]

            # 计算span的对比度，低于0.20的span不进行ocr
            if calculate_contrast(img_crop, img_mode="bgr") <= 0.17:
                cell_box_map[i] = [[box, "", 0.1]]
                # logger.debug(f"Box {i} skipped due to low contrast.")
                continue

            img_crop_list.append(img_crop)
            img_crop_info_list.append([i, box])

        if len(img_crop_list) > 0:
            # 进行ocr识别
            ocr_result = self.ocr_engine.ocr(img_crop_list, det=False)
            # ocr_result = [[]]
            # for crop_img in img_crop_list:
            #     tmp_ocr_result = self.ocr_engine.ocr(crop_img)
            #     if (
            #         tmp_ocr_result[0]
            #         and len(tmp_ocr_result[0]) > 0
            #         and isinstance(tmp_ocr_result[0], list)
            #         and len(tmp_ocr_result[0][0]) == 2
            #     ):
            #         ocr_result[0].append(tmp_ocr_result[0][0][1])
            #     else:
            #         ocr_result[0].append(("", 0.0))

            if not ocr_result or not isinstance(ocr_result, list) or len(ocr_result) == 0:
                logger.warning("OCR engine returned no results or invalid result for image crops.")
                return cell_box_map
            ocr_res_list = ocr_result[0]
            if not isinstance(ocr_res_list, list) or len(ocr_res_list) != len(img_crop_list):
                logger.warning("OCR result list length does not match image crop list length.")
                return cell_box_map
            for j, ocr_res in enumerate(ocr_res_list):
                img_crop_info_list[j].append(ocr_res)

            for i, box, ocr_res in img_crop_info_list:
                # 处理ocr结果
                ocr_text, ocr_score = ocr_res
                # logger.debug(f"OCR result for box {i}: {ocr_text} with score {ocr_score}")
                if self._should_drop_blank_cell_rec_result(ocr_text, ocr_score):
                    # logger.warning(f"Low confidence OCR result for box {i}: {ocr_text} with score {ocr_score}")
                    box = sorted_polygons[i]
                    cell_box_map[i] = [[box, "", 0.1]]
                    continue
                cell_box_map[i] = [[box, html.escape(ocr_text), ocr_score]]

        return cell_box_map


class UnetTableModel:
    def __init__(self, ocr_engine: Any, *, model_path: str | None = None, small_backend: str | None = None) -> None:
        """加载所选模型栈的有线表格资源并共享其 OCR 引擎。"""
        model_path = model_path or str(small_model_repo(small_backend).unet_structure.ensure())
        wired_input_args = WiredTableInput(model_path=model_path, small_backend=small_backend)
        self.wired_table_model = WiredTableRecognition(wired_input_args, ocr_engine)
        self.ocr_engine = ocr_engine

    def detect(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """仅提取物理框，保留旋转框用于选中后恢复逻辑行列。"""
        model = self.wired_table_model
        boxes, rotated = model.table_structure(model.load_img(rgb))
        return (boxes, rotated) if boxes is not None and len(boxes) else None

    def render(
        self,
        rgb: np.ndarray,
        structure: tuple[np.ndarray, np.ndarray],
        tokens: list,
        atomic: frozenset[int],
        *,
        image_boxes: dict[int, BBox] | None = None,
    ) -> str:
        """复用已推理的结构做文字归格和空格补读，避免第二次运行 UNet。"""
        output = self.wired_table_model(rgb, tokens, structure=structure, atomic_token_indices=atomic, image_boxes=image_boxes)
        return output.pred_html or ""
