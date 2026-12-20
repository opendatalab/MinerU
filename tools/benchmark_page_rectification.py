#!/usr/bin/env python3
r"""Compare MinerU OCR with page rectification off and on, using one process per tier/mode.

Paired subsets with matching image stems (repeat --split-gt for different annotations)::

    python tools/benchmark_page_rectification.py --images-root subsets --splits clean,real5_skew,real5_warping,wild \
        --gt-json paired.json --split-gt wild=wild.json --omnidocbench-dir ./OmniDocBench --output-dir runs/paired

For full Real5-OmniDocBench, Wild-OmniDocBench or OmniDocBench, point --images-dir at one
image folder and use its matching annotations. Example on Linux with TeX Live installed::

    python tools/benchmark_page_rectification.py --images-dir data/Real5/Skew --split-name real5_skew \
        --gt-json data/Real5/annotations.json --omnidocbench-dir ./OmniDocBench --eval-python ./eval/bin/python \
        --use-cdm --output-dir runs/real5_skew

Use --infer-only without OmniDocBench, then --eval-only with the same inputs and output directory.
Add --compare-image-analysis to run Advanced with image analysis enabled and score both
the product Markdown and a source view of the same inference. Other tiers are unchanged.
Evaluation needs PyYAML in the driving Python and OmniDocBench dependencies in --eval-python.
The proxy uses formula edit similarity and per-table TEDS. Official CDM scoring uses page averages.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mineru.parser import ParseResult

__all__ = ["main"]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TIERS = "flash,basic,standard,advanced"
MODES = "off,on"


def _csv(value: str) -> list[str]:
    """按输入顺序拆分逗号列表，避免重复执行相同组合。"""
    return list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def _parse_args() -> argparse.Namespace:
    """校验输入目录、运行阶段及各数据集的标注覆盖范围。"""
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--images-root", type=Path, help="Parent folder of the named splits.")
    source.add_argument("--images-dir", type=Path, help="Single folder of page images.")
    cli.add_argument("--splits", type=_csv, help="Comma-separated subfolders of --images-root.")
    cli.add_argument("--split-name", help="Single split name (default: image folder name).")
    cli.add_argument("--gt-json", type=Path, help="Default OmniDocBench ground truth.")
    cli.add_argument("--split-gt", action="append", default=[], metavar="SPLIT=PATH", help="Repeatable GT override.")
    cli.add_argument("--tiers", type=_csv, default=TIERS, help=f"Comma-separated tiers (default: {TIERS}).")
    cli.add_argument("--modes", type=_csv, default=MODES, help="Rectification modes (default: off,on).")
    cli.add_argument("--max-pages", type=int, default=0, help="First N sorted images per split and matching GT (0: all).")
    cli.add_argument(
        "--output-dir", type=Path, default=Path("rectification_benchmark"), help="Prediction and report directory."
    )
    cli.add_argument("--mineru-python", default=sys.executable, help="Inference Python (default: current interpreter).")
    cli.add_argument("--eval-python", default=sys.executable, help="Evaluation Python (default: current interpreter).")
    cli.add_argument("--omnidocbench-dir", type=Path, help="OmniDocBench checkout containing pdf_validation.py.")
    cli.add_argument("--allow-llm-aided", action="store_true", help="Respect configured LLM title and table features.")
    cli.add_argument(
        "--compare-image-analysis", action="store_true", help="Score Advanced with and without supplemental image descriptions."
    )
    cli.add_argument("--use-cdm", action="store_true", help="Evaluate formulas with official CDM (requires TeX Live).")
    cli.add_argument("--eval-workers", type=int, default=4, help="Workers for matching, TEDS and CDM (default: 4).")
    cli.add_argument("--resume", action="store_true", help="Reuse nonempty Markdown predictions and their timings.")
    phase = cli.add_mutually_exclusive_group()
    phase.add_argument("--eval-only", action="store_true", help="Score existing predictions without inference.")
    phase.add_argument(
        "--infer-only", action="store_true", help="Generate predictions and timing summaries without evaluation."
    )
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if not args.tiers or set(args.tiers) - set(TIERS.split(",")):
        cli.error(f"--tiers must be selected from {TIERS}")
    if not args.modes or set(args.modes) - set(MODES.split(",")):
        cli.error("--modes must be selected from off,on")
    if args.worker and tuple(args.worker) not in product(args.tiers, args.modes):
        cli.error("invalid worker tier or mode")
    if args.max_pages < 0 or args.eval_workers < 1:
        cli.error("--max-pages must be nonnegative and --eval-workers must be positive")
    if args.images_dir:
        if args.splits is not None:
            cli.error("--splits requires --images-root")
        folders = {args.split_name or args.images_dir.resolve().name: args.images_dir}
    else:
        if not args.splits or args.split_name:
            cli.error("use --images-root with --splits, or --images-dir with optional --split-name")
        folders = {name: args.images_root / name for name in args.splits}

    args.images = {}
    for name, folder in folders.items():
        if name in {"", ".", ".."} or Path(name).name != name or not folder.is_dir():
            cli.error(f"invalid split name or directory: {name}={folder}")
        images = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("._")
        )[: args.max_pages or None]
        if not images or len({p.stem for p in images}) != len(images):
            cli.error(f"{folder} must contain images with unique stems")
        args.images[name] = images

    args.gt = dict.fromkeys(folders, args.gt_json)
    for spec in args.split_gt:
        name, _, path = spec.partition("=")
        if name not in folders or not path:
            cli.error(f"expected --split-gt SPLIT=PATH for a selected split, got {spec!r}")
        args.gt[name] = Path(path)
    if not args.infer_only:
        if not args.omnidocbench_dir or not (args.omnidocbench_dir / "pdf_validation.py").is_file():
            cli.error("evaluation requires --omnidocbench-dir containing pdf_validation.py")
        for name, path in args.gt.items():
            if not path or not path.is_file():
                cli.error(f"provide --gt-json or --split-gt {name}=PATH for evaluation")
    args.output_dir = args.output_dir.resolve()
    return args


def _write_json(path: Path, data: Any) -> None:
    """统一写出可读的 UTF-8 标注、计时或汇总文件。"""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _timing(path: Path) -> dict[str, Any]:
    """读取同档位和模式的历史计时，保留未参与本轮的分组。"""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _timing_summary(images: list[Path], seconds: dict[str, float]) -> dict[str, int | float | None]:
    """仅汇总本次选择的有效计时，缺页时禁止用子集速度替代整组均值。"""
    values = [seconds.get(image.name) for image in images]
    elapsed = [v for v in values if type(v) in (int, float) and math.isfinite(v) and v >= 0]
    complete = len(elapsed) == len(images) and bool(images)
    return {
        "timed_pages": len(elapsed),
        "total_sec": round(sum(elapsed), 3) if complete else None,
        "avg_sec_per_page": round(sum(elapsed) / len(images), 3) if complete else None,
    }


def _source_markdown(result: ParseResult) -> str:
    """只在评测副本移除与原图并存的解读，保留图题、脚注、独立表格及无图的文字。"""
    from mineru.parser import ParseResult
    from mineru.types import ChartBlock, ChartBodyBlock, ImageBlock, ImageBodyBlock

    source = ParseResult(result.middle_json.model_copy(deep=True))
    for page in source.pages:
        for block in page.blocks:
            if isinstance(block, (ImageBlock, ChartBlock)):
                for child in block.content:
                    if isinstance(child, (ImageBodyBlock, ChartBodyBlock)) and (
                        child.image_path or child.image_url or child.image_base64
                    ):
                        child.content = ""
    return source.markdown()


def _run_paths(args: argparse.Namespace, tier: str, mode: str, split: str) -> tuple[Path, dict[str, Path]]:
    """对照组共享一次推理计时，与关闭图片解读的历史结果分目录保存。"""
    name = f"{tier}__{mode}"
    paired = tier == "advanced" and args.compare_image_analysis
    if paired:
        name += "__analysis"
    pred = args.output_dir / "preds" / f"{split}__{name}"
    views = {"product": pred, "source": pred.with_name(pred.name + "__source")} if paired else {"default": pred}
    return args.output_dir / "timing" / f"{name}.json", views


def _infer(args: argparse.Namespace, tier: str, mode: str) -> None:
    """在独立进程中先设置环境再加载模型，跨分组复用解析器。"""
    os.environ["MINERU_MODEL_PAGE_RECTIFICATION"] = "true" if mode == "on" else "false"
    if not args.allow_llm_aided:
        os.environ["MINERU_LLM_AIDED_FEATURES_TITLE_LEVELING"] = "false"
        os.environ["MINERU_LLM_AIDED_FEATURES_CROSS_PAGE_TABLE_CELL_MERGE"] = "false"

    from mineru.parser import MinerUParser

    paired = tier == "advanced" and args.compare_image_analysis
    with MinerUParser(tier=tier, parse_mode="ocr", image_analysis=paired) as parser:
        for split, images in args.images.items():
            timing, views = _run_paths(args, tier, mode, split)
            timing.parent.mkdir(parents=True, exist_ok=True)
            stats = _timing(timing)
            for pred in views.values():
                pred.mkdir(parents=True, exist_ok=True)
            previous = stats.get(split, {})
            seconds = previous.get("seconds_by_image", {})
            names = {p.name for p in images}
            errors = [error for error in previous.get("errors", []) if error["image"] not in names]
            pending = []
            for image in images:
                paths = {view: folder / f"{image.stem}.md" for view, folder in views.items()}
                # 双视图要等两份文件都写完并记录耗时，避免中断后混用两次推理的结果。
                if (
                    args.resume
                    and (not paired or image.name in seconds)
                    and all(md.is_file() and md.stat().st_size for md in paths.values())
                ):
                    continue
                seconds.pop(image.name, None)
                pending.append((image, paths))

            # 重跑前先使旧计时失效，即使中断也不会把上轮耗时配给新产物。
            record = stats[split] = {
                "pages": len(images),
                "processed": 0,
                "skipped_resume": len(images) - len(pending),
                "errors": errors,
                "seconds_by_image": seconds,
                **_timing_summary(images, seconds),
            }
            _write_json(timing, stats)
            for index, (image, paths) in enumerate(pending, 1):
                start = time.perf_counter()
                try:
                    result = parser.parse(image)
                    markdown = result.markdown()
                    source = _source_markdown(result) if paired else None
                except Exception as exc:
                    errors.append({"image": image.name, "error": f"{type(exc).__name__}: {exc}"})
                    seconds.pop(image.name, None)
                    for md in paths.values():
                        md.write_text("", encoding="utf-8")
                    status = f"ERROR: {exc}"
                else:
                    for view, md in paths.items():
                        md.write_text(source if view == "source" else markdown, encoding="utf-8")
                    seconds[image.name] = time.perf_counter() - start
                    status = f"{seconds[image.name]:.2f}s"
                    record["processed"] += 1
                record.update(_timing_summary(images, seconds))
                _write_json(timing, stats)
                print(f"[{split}__{timing.stem}] {index}/{len(pending)} {image.name} {status}", flush=True)


def _subset_gt(source: Path, images: list[Path], target: Path) -> Path:
    """按文件主名过滤本轮评测页标注，并统一 3 字符后缀以匹配 OmniDocBench 查找规则。"""
    stems = {p.stem for p in images}
    pages = json.loads(source.read_text(encoding="utf-8"))
    selected = []
    for page in pages:
        stem = Path(page["page_info"]["image_path"]).stem
        if stem in stems:
            page["page_info"]["image_path"] = f"{stem}.png"
            selected.append(page)
    if len(selected) != len(stems) or {Path(p["page_info"]["image_path"]).stem for p in selected} != stems:
        raise ValueError(f"{source} must have exactly one annotation per selected image")
    _write_json(target, selected)
    return target


def _metrics(raw: dict[str, Any], use_cdm: bool) -> dict[str, float | None]:
    """按官方页均值计算 CDM 总分，另列公式编辑距离代理分，缺失项留空。"""

    def score(element: str, metric: str = "Edit_dist", *, page: bool = False) -> float | None:
        """空类别可能返回 NaN，不能作为有效分数参与计算。"""
        data = raw.get(element, {})
        if metric == "Edit_dist":
            value = data.get("all", {}).get(metric, {}).get("ALL_page_avg")
        elif page:
            value = data.get("page", {}).get(metric, {}).get("ALL")
        else:
            value = data.get("all", {}).get(metric, {}).get("all")
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    text = score("text_block")
    formula = score("display_formula")
    cdm = score("display_formula", "CDM", page=True) if use_cdm else None
    teds = score("table", "TEDS", page=use_cdm)
    structure = score("table", "TEDS_structure_only", page=use_cdm)

    def overall(similarity: float | None, table: float | None) -> float | None:
        """将文本、公式和表格相似度等权换算为百分制。"""
        if text is None or similarity is None or table is None:
            return None
        return round((1 - text + similarity + table) * 100 / 3, 2)

    edits = {
        "text_edit": text,
        "formula_edit": formula,
        "table_edit": score("table"),
        "reading_order_edit": score("reading_order"),
    }
    similarities = {"formula_cdm": cdm, "table_teds": teds, "table_teds_s": structure}
    return {
        "overall_cdm": overall(cdm, teds),
        "overall_edit_proxy": overall(1 - formula if formula is not None else None, score("table", "TEDS")),
        **{k: round(v, 4) if v is not None else None for k, v in edits.items()},
        **{k: round(v * 100, 2) if v is not None else None for k, v in similarities.items()},
    }


def _evaluate(args: argparse.Namespace, pred: Path, gt: Path) -> dict[str, float | None]:
    """在输出目录内运行官方评测，切换页数或指标时重新计算结果。"""
    import yaml

    work = args.output_dir / "eval_work"
    (work / "result").mkdir(parents=True, exist_ok=True)
    workers = args.eval_workers
    formula = {"metric": ["Edit_dist", "CDM"], "cdm_workers": workers} if args.use_cdm else {"metric": ["Edit_dist"]}
    config = {
        "metrics": {
            "text_block": {"metric": ["Edit_dist"]},
            "display_formula": formula,
            "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": workers},
            "reading_order": {"metric": ["Edit_dist"]},
        },
        "dataset": {
            "dataset_name": "end2end_dataset",
            "ground_truth": {"data_path": str(gt.resolve())},
            "prediction": {"data_path": str(pred)},
            "match_method": "quick_match",
            "match_workers": workers,
        },
    }
    name = f"{pred.name}_quick_match"
    cfg = work / f"{name}.yaml"
    cfg.write_text(yaml.safe_dump({"end2end_eval": config}, sort_keys=False), encoding="utf-8")
    repo = args.omnidocbench_dir.resolve()
    python = Path(args.eval_python).absolute() if Path(args.eval_python).is_file() else args.eval_python
    subprocess.run([python, repo / "pdf_validation.py", "--config", cfg], cwd=work, check=True)
    result = work / "result" / f"{name}_metric_result.json"
    return _metrics(json.loads(result.read_text(encoding="utf-8")), args.use_cdm)


def _summarize(output: Path, rows: list[dict[str, Any]]) -> None:
    """输出完整 JSON 和便于横向比较的 Markdown 表格。"""
    _write_json(output / "summary.json", rows)
    columns = {
        "split": "Split",
        "tier": "Tier",
        "mode": "Mode",
        "view": "View",
        "pages": "Pages",
        "timed_pages": "Timed",
        "errors": "Errors",
        "avg_sec_per_page": "s/page",
    }
    if "overall_cdm" in rows[0]:
        columns.update(
            overall_cdm="Overall CDM↑",
            overall_edit_proxy="Proxy↑",
            text_edit="Text Edit↓",
            formula_edit="Formula Edit↓",
            formula_cdm="Formula CDM↑",
            table_teds="TEDS↑",
            table_teds_s="TEDS-S↑",
            reading_order_edit="RO Edit↓",
        )
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + " --- |" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[k]) if row[k] is not None else "—" for k in columns) + " |")
    report = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(report, encoding="utf-8")
    print(report)


def main() -> None:
    """依次执行各档位和开关组合，按分组共享临时标注并汇总结果。"""
    args = _parse_args()
    if args.worker:
        _infer(args, *args.worker)
        return

    runs = list(product(args.tiers, args.modes))
    if not args.eval_only:
        for tier, mode in runs:
            subprocess.run([args.mineru_python, __file__, *sys.argv[1:], "--worker", tier, mode], check=True)

    rows = []
    for split, images in args.images.items():
        names = {p.name for p in images}
        with TemporaryDirectory() as tmp:
            gt = args.gt[split]
            if not args.infer_only:
                gt = _subset_gt(gt, images, Path(tmp) / "gt.json")
            for tier, mode in runs:
                timing, views = _run_paths(args, tier, mode, split)
                stats = _timing(timing).get(split, {})
                seconds = stats.get("seconds_by_image", {})
                row = {"split": split, "tier": tier, "mode": mode, "pages": len(images)}
                row.update(_timing_summary(images, seconds))
                row["errors"] = sum(e["image"] in names for e in stats.get("errors", []))
                if args.eval_only and "source" in views:
                    # 已记录的失败页仍按空预测计分，未完成的配对需要先续跑。
                    pending = names - seconds.keys() - {e["image"] for e in stats.get("errors", [])}
                    if pending:
                        raise ValueError(f"Incomplete paired output for {min(pending)}, run with --resume before evaluation.")
                for view, pred in views.items():
                    if args.eval_only:
                        for image in images:
                            md = pred / f"{image.stem}.md"
                            if not md.is_file():
                                raise FileNotFoundError(md)
                    metrics = {} if args.infer_only else _evaluate(args, pred, gt)
                    rows.append({**row, "view": view, **metrics})
    _summarize(args.output_dir, rows)


if __name__ == "__main__":
    main()
