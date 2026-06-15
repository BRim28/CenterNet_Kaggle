#!/usr/bin/env python3
"""Export Detectron2 COCO eval outputs to CSV/XLSX and overlay images.

Designed for the CenterNet2_Kaggle KidneyStone COCO-format dataset, but works
with any Detectron2 COCO-style dataset registered with MetadataCatalog.
"""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import os.path as osp
import pickle
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import torch


COLUMN_NAMES = [
    "img_id", "lesion_id", "gt_id", "pred_id", "conf", "n_gt", "n_pred",
    "img_h", "img_w", "les_h", "les_w", "img_area", "les_area",
    "les_rat", "iou", "gt_x1", "gt_y1", "gt_x2", "gt_y2", "pred_x1",
    "pred_y1", "pred_x2", "pred_y2", "overlay",
]


def _import_detectron2(name: str):
    return importlib.import_module(name)


def load_predictions(output_folder: str):
    json_path = osp.join(output_folder, "coco_instances_results.json")
    pth_path = osp.join(output_folder, "instances_predictions.pth")

    if osp.exists(json_path):
        with open(json_path, "r") as handle:
            return json.load(handle)

    if osp.exists(pth_path):
        return torch.load(pth_path, map_location="cpu")

    raise FileNotFoundError(
        f"Could not find COCO predictions in {output_folder}; expected "
        "coco_instances_results.json or instances_predictions.pth"
    )


def bbox_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def resolve_image_path(metadata, file_name):
    image_root = getattr(metadata, "image_root", "") or getattr(metadata, "img_root", "") or ""
    if osp.isabs(file_name) and osp.exists(file_name):
        return file_name
    if image_root:
        candidate = osp.join(image_root, file_name)
        if osp.exists(candidate):
            return candidate
        # If image_root is relative, also try resolving it from cwd.
        candidate = osp.abspath(candidate)
        if osp.exists(candidate):
            return candidate
    if osp.exists(file_name):
        return file_name
    return osp.join(image_root, file_name) if image_root else file_name


def image_ids_from_coco(coco_api):
    if hasattr(coco_api, "getImgIds"):
        return coco_api.getImgIds()
    if hasattr(coco_api, "get_img_ids"):
        return coco_api.get_img_ids()
    return list(coco_api.imgs.keys())


def ann_ids_for_image(coco_api, img_id):
    if hasattr(coco_api, "getAnnIds"):
        try:
            return coco_api.getAnnIds(imgIds=[img_id])
        except TypeError:
            return coco_api.getAnnIds(img_ids=[img_id])
    if hasattr(coco_api, "get_ann_ids"):
        return coco_api.get_ann_ids(img_ids=[img_id])
    raise AttributeError("COCO API object does not expose annotation id lookup.")


def load_anns_for_image(coco_api, ann_ids):
    if hasattr(coco_api, "loadAnns"):
        return coco_api.loadAnns(ann_ids)
    if hasattr(coco_api, "load_anns"):
        return coco_api.load_anns(ann_ids)
    raise AttributeError("COCO API object does not expose annotation loading.")


def group_predictions_by_image(predictions):
    grouped = defaultdict(list)
    if predictions and isinstance(predictions[0], dict) and "image_id" in predictions[0]:
        for pred in predictions:
            grouped[int(pred["image_id"])].append(pred)
        return grouped

    # Fallback for Detectron2 instances_predictions.pth structure.
    if predictions and isinstance(predictions[0], dict) and "instances" in predictions[0]:
        for pred in predictions:
            image_id = int(pred["image_id"])
            for inst in pred["instances"]:
                grouped[image_id].append(inst)
        return grouped

    raise ValueError("Unsupported prediction format for export.")


def _prediction_to_bbox(pred):
    if isinstance(pred, dict):
        bbox = pred.get("bbox", [])
        score = float(pred.get("score", pred.get("conf", 0.0)) or 0.0)
        if len(bbox) < 4:
            return None
        x, y, w, h = [float(v) for v in bbox[:4]]
        return [x, y, x + w, y + h, score]

    if hasattr(pred, "tolist"):
        pred = pred.tolist()

    if isinstance(pred, (list, tuple)) and len(pred) >= 4:
        return [float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3]), float(pred[4]) if len(pred) > 4 else 0.0]

    return None


def draw_overlay(image_path, pred_infos, gt_boxes, output_path):
    image = plt.imread(image_path)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)

    n_pred = len(pred_infos)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i / max(1, n_pred)) for i in range(n_pred)]

    def _try_parse_bbox(vals):
        try:
            vals = [float(v) for v in vals[:4]]
        except Exception:
            return None
        x1, y1, x2, y2 = vals
        if x2 > x1 and y2 > y1:
            return [x1, y1, x2, y2]
        alt = [vals[0], vals[2], vals[1], vals[3]]
        if alt[2] > alt[0] and alt[3] > alt[1]:
            return alt
        return None

    valid_pred_infos = []
    for i, info in enumerate(pred_infos):
        bbox = _try_parse_bbox(info.get("bbox", [])) if isinstance(info, dict) else None
        if bbox is None:
            continue
        merged_info = dict(info)
        merged_info["bbox"] = bbox
        valid_pred_infos.append((i, merged_info))

    for idx, info in valid_pred_infos:
        # print(type(info))
        # print(len(info))
        # print(info.keys())
        x1, y1, x2, y2 = info["bbox"]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=colors[idx], linewidth=2))

    for bbox in gt_boxes:
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except Exception:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2))

    legend_patches = [Patch(facecolor="none", edgecolor="lime", label="GT")]
    for idx, info in valid_pred_infos:
        label = f"Pred {info.get('pred_id', idx + 1)}: IoU={info.get('iou', 0.0):.3f}, Conf={info.get('conf', 0.0):.3f}"
        legend_patches.append(Patch(facecolor="none", edgecolor=colors[idx], label=label))

    if legend_patches:
        ax.legend(handles=legend_patches, loc="upper right", fontsize="small")

    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def column_letter(index):
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def cell_xml(ref, value):
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            value = ""
        else:
            return f'<c r="{ref}"><v>{value}</v></c>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>'


def write_xlsx(path, rows):
    headers = COLUMN_NAMES
    all_rows = [headers] + [[row[col] for col in headers] for row in rows]
    sheet_rows = []
    for row_index, row_values in enumerate(all_rows, start=1):
        cells = []
        for col_index, value in enumerate(row_values, start=1):
            ref = f"{column_letter(col_index)}{row_index}"
            cells.append(cell_xml(ref, value))
        sheet_rows.append(f'<row r="{row_index}">' + "".join(cells) + "</row>")

    dimension = f"A1:{column_letter(len(headers))}{len(all_rows)}"
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<dimension ref="{dimension}"/>'
        '<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
        '<sheetFormatPr defaultRowHeight="15"/>'
        f'<sheetData>{"".join(sheet_rows)}</sheetData>'
        '</worksheet>'
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Results" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        '</styleSheet>'
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels_xml)
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        archive.writestr("xl/styles.xml", styles_xml)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMN_NAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_eval_artifacts(cfg, dataset_name, output_folder, excel_name="eval_results.xlsx", csv_name="eval_results.csv"):
    detectron2_data = _import_detectron2("detectron2.data")
    MetadataCatalog = detectron2_data.MetadataCatalog

    metadata = MetadataCatalog.get(dataset_name)
    json_file = getattr(metadata, "json_file", None)
    if not json_file:
        raise AttributeError(f"Dataset '{dataset_name}' does not have json_file metadata for export.")

    pycocotools_coco = _import_detectron2("pycocotools.coco")
    coco = pycocotools_coco.COCO(json_file)
    predictions = load_predictions(output_folder)
    grouped_predictions = group_predictions_by_image(predictions)

    rows = []
    overlay_dir = osp.join(output_folder, "overlays")
    os.makedirs(overlay_dir, exist_ok=True)

    image_ids = image_ids_from_coco(coco)
    for img_id in image_ids:
        img_info = coco.imgs[img_id]
        file_name = img_info["file_name"]
        image_path = resolve_image_path(metadata, file_name)
        ann_ids = ann_ids_for_image(coco, img_id)
        anns = load_anns_for_image(coco, ann_ids)

        pred_records = grouped_predictions.get(int(img_id), [])
        pred_boxes = []
        pred_confs = []
        for pred in pred_records:
            bbox = _prediction_to_bbox(pred)
            if bbox is None:
                continue
            pred_boxes.append(bbox[:4])
            pred_confs.append(bbox[4])

        gt_boxes = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            gt_boxes.append([x, y, x + w, y + h])

        pair_scores = []
        for gt_index, gt_box in enumerate(gt_boxes):
            for pred_index, pred_box in enumerate(pred_boxes):
                pair_scores.append((bbox_iou(pred_box, gt_box), gt_index, pred_index))
        pair_scores.sort(reverse=True, key=lambda item: item[0])

        matched_gt = set()
        matched_pred = set()
        gt_to_pred = {}
        for iou, gt_index, pred_index in pair_scores:
            if iou < 0.5:
                break
            if gt_index in matched_gt or pred_index in matched_pred:
                continue
            matched_gt.add(gt_index)
            matched_pred.add(pred_index)
            gt_to_pred[gt_index] = (pred_index + 1, iou, pred_confs[pred_index])

        img_h = int(img_info["height"])
        img_w = int(img_info["width"])
        img_area = img_h * img_w
        overlay_rel = osp.relpath(osp.join(overlay_dir, f"{Path(file_name).stem}.png"), start=output_folder)

        for lesion_id, gt_box in enumerate(gt_boxes, start=1):
            les_w = int(round(gt_box[2] - gt_box[0]))
            les_h = int(round(gt_box[3] - gt_box[1]))
            les_area = les_w * les_h
            les_rat = float((les_area / img_area) * 100.0) if img_area else 0.0
            pred_id, best_iou, conf = gt_to_pred.get(lesion_id - 1, ("", 0.0, 0.0))
            if pred_id == "":
                continue
            pred_box = pred_boxes[pred_id - 1]
            rows.append({
                "img_id": Path(file_name).name,
                "lesion_id": lesion_id,
                "gt_id": lesion_id,
                "pred_id": pred_id,
                "conf": conf,
                "n_gt": len(anns),
                "n_pred": len(pred_boxes),
                "img_h": img_h,
                "img_w": img_w,
                "les_h": les_h,
                "les_w": les_w,
                "img_area": img_area,
                "les_area": les_area,
                "les_rat": les_rat,
                "iou": best_iou,
                "gt_x1": gt_box[0],
                "gt_y1": gt_box[1],
                "gt_x2": gt_box[2],
                "gt_y2": gt_box[3],
                "pred_x1": pred_box[0],
                "pred_y1": pred_box[1],
                "pred_x2": pred_box[2],
                "pred_y2": pred_box[3],
                "overlay": overlay_rel,
            })

        for pred_index in range(len(pred_boxes)):
            if pred_index not in matched_pred:
                pred_box = pred_boxes[pred_index]
                rows.append({
                    "img_id": Path(file_name).name,
                    "lesion_id": "",
                    "gt_id": "",
                    "pred_id": pred_index + 1,
                    "conf": pred_confs[pred_index],
                    "n_gt": len(anns),
                    "n_pred": len(pred_boxes),
                    "img_h": img_h,
                    "img_w": img_w,
                    "les_h": "",
                    "les_w": "",
                    "img_area": img_area,
                    "les_area": "",
                    "les_rat": "",
                    "iou": 0.0,
                    "gt_x1": "",
                    "gt_y1": "",
                    "gt_x2": "",
                    "gt_y2": "",
                    "pred_x1": pred_box[0],
                    "pred_y1": pred_box[1],
                    "pred_x2": pred_box[2],
                    "pred_y2": pred_box[3],
                    "overlay": overlay_rel,
                })

        pred_infos = []
        pred_to_gt = {pred_idx_plus1 - 1: (gt_idx, iou_val) for gt_idx, (pred_idx_plus1, iou_val, _) in gt_to_pred.items()}
        for pred_index in range(len(pred_boxes)):
            pred_infos.append({
                "bbox": pred_boxes[pred_index],
                "conf": pred_confs[pred_index],
                "iou": pred_to_gt.get(pred_index, (None, 0.0))[1],
                "pred_id": pred_index + 1,
            })

        if osp.exists(image_path):
            draw_overlay(image_path, pred_infos, gt_boxes, osp.join(overlay_dir, f"{Path(file_name).stem}.png"))

    excel_out = osp.join(output_folder, excel_name)
    csv_out = osp.join(output_folder, csv_name)
    write_xlsx(excel_out, rows)
    write_csv(csv_out, rows)

    return {
        "excel_out": excel_out,
        "csv_out": csv_out,
        "overlay_dir": overlay_dir,
        "num_rows": len(rows),
    }
