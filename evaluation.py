import argparse
import csv
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, generate_binary_structure
from skimage.metrics import structural_similarity
from sklearn.metrics import auc, roc_auc_score, roc_curve


CLIENTS = {"T1": (1, 2, 3, 4), "T6": (5, 6), "T1_denoising": (25, 26, 27, 28),
           "T2": (7, 8, 9, 10), "T3": (11, 12, 13, 14, 3),
           "T4": (15, 16, 17, 18, 19, 20), "T5": (21, 22, 23, 24), "T7": (15, 16, 17, 18, 19, 20)}
CELLS = ("neutrophil", "eosinophil", "basophil", "lymphocyte", "monocyte",
         "immature_granulocyte", "erythroblast", "platelet")
ORGANS = ("kidney_left", "kidney_right", "liver", "spleen", "pancreas", "stomach")
CT_PROTOCOLS = {
    "normalized-255": "Centered 256x256; independent per-image min-max to 0-255; RMSE in normalized units.",
    "fixed-hu": "Full images; shared 3000 HU range (-1000 to 2000 HU), no clipping; RMSE in HU.",
}
BOOTSTRAP_METRICS = {"T1": ("psnr", "ssim"), "T6": ("psnr", "ssim"), "T2": ("rmse", "ssim")}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def resolved(value, root):
    return str((Path(root) / value).resolve())


class References:
    def __init__(self, path, root):
        self.root, self.index = root, defaultdict(list)
        for row in read_csv(path) if path else []:
            if row.get("split", "test") != "test":
                continue
            client_value = row.get("client", "") or row.get("data_client", "")
            client = str(int(client_value)) if client_value else "*"
            for field in ("image_id", "case_id"):
                if row.get(field):
                    self.index[client, field, row[field]].append(row)
            source = next((row[k] for k in ("source_path", "source", "image", "path") if row.get(k)), "")
            if source:
                self.index[client, "source", resolved(source, root)].append(row)

    def find(self, item):
        source = next((item[k] for k in ("source_path", "source", "path") if item.get(k)), "")
        queries = [("image_id", item.get("image_id", "")),
                   ("source", resolved(source, self.root) if source else ""),
                   ("case_id", item.get("case_id", ""))]
        for field, value in queries:
            if not value:
                continue
            rows = self.index.get((str(item["client"]), field, value), []) or self.index.get(("*", field, value), [])
            if rows:
                if len(rows) != 1:
                    raise ValueError(f"Ambiguous reference for client {item['client']}, {field}={value}; identify each source image.")
                return rows[0]
        raise ValueError(f"Missing reference/ROI entry: {item}")


@lru_cache(maxsize=2)
def load_array(path, key=""):
    file = Path(path)
    spacing, affine = None, None
    if file.name.endswith((".nii", ".nii.gz")):
        image = nib.load(file)
        factor = {"meter": 1000., "micron": .001}.get(image.header.get_xyzt_units()[0], 1.)
        value = np.asanyarray(image.dataobj)
        spacing = tuple(v * factor for v in image.header.get_zooms())
        affine = image.affine.copy()
        affine[:3] *= factor
    elif file.suffix == ".npy":
        value = np.load(file, allow_pickle=False)
    elif file.suffix.lower() in {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}:
        with Image.open(file) as image:
            value = np.array(image)
        if value.ndim == 3:
            if not np.array_equal(value[..., 0], value[..., 1]) or not np.array_equal(value[..., 0], value[..., 2]):
                raise ValueError(f"Reference masks must be grayscale: {file}")
            value = value[..., 0]
    else:
        if file.suffix == ".npz":
            with np.load(file, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
        elif file.suffix.lower() in {".h5", ".hdf5"}:
            with h5py.File(file, "r") as data:
                chosen = key or next((k for k in ("reconstruction_rss", "target", "mask", "segmentation") if k in data), "")
                if not chosen:
                    raise ValueError(f"Specify a reference key for {file}")
                arrays = {chosen: data[chosen][()]}
                key = chosen
        else:
            arrays = loadmat(file)
        chosen = key or next((k for k in ("target", "ndct", "mask", "segmentation", "label", "data", "arr_0", "image") if k in arrays), "")
        if chosen not in arrays:
            raise ValueError(f"Missing reference array {chosen!r}: {file}")
        value = arrays[chosen]
        if "spacing" in arrays:
            spacing = tuple(np.asarray(arrays["spacing"]).ravel())
    return np.asarray(value), spacing, affine


def numbers(text):
    return tuple(float(x) for x in re.split(r"[,x\s]+", str(text).strip("[]() ")) if x)


def reference(row, item, prediction, args):
    name = next((row[k] for k in ("reference", "mask", "path") if row.get(k)), "")
    if not name:
        raise ValueError("Reference CSV needs reference or mask; path also accepts a prepared reference file.")
    path = resolved(name, args.data_root)
    value, spacing, affine = load_array(path, row.get("reference_key", "") or args.reference_key)
    if args.task == "T3" and args.space == "preprocessed" and value.ndim == 4:
        if value.shape[0] != 2:
            raise ValueError("nnU-Net reference data must contain image and label channels.")
        value = value[1]
    if value.ndim == prediction.ndim + 1:
        index = row.get("slice", item.get("slice"))
        if index is None or index == "":
            raise ValueError(f"Specify a reference slice: {path}")
        axis = int(row.get("axis", 2 if path.endswith((".nii", ".nii.gz")) else 0))
        value = np.take(value, int(index), axis=axis)
        if spacing is not None:
            spacing = tuple(v for i, v in enumerate(spacing) if i != axis)
        affine = None
    spacing = numbers(row["spacing"]) if row.get("spacing") else spacing
    return value, spacing, affine, path


def validate_pair(prediction, truth):
    if prediction.shape != truth.shape or not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError(f"Prediction/reference shape or finite-value mismatch: {prediction.shape}, {truth.shape}")
    if np.iscomplexobj(prediction) or np.iscomplexobj(truth):
        raise ValueError("Evaluate magnitude MRI images or real CT images, not complex arrays.")


def ct_normalized_crop(image):
    size = 256
    if min(image.shape) < size:
        raise ValueError("The normalized-255 protocol needs a 256x256 center crop; use --ct-protocol fixed-hu for smaller images.")
    y, x = ((length - size) // 2 for length in image.shape)
    crop = image[y:y + size, x:x + size].astype(np.float32)
    minimum = crop.min()
    span = crop.max() - minimum
    if span == 0:
        raise ValueError("The normalized-255 min-max normalization is undefined for a constant crop.")
    return 255. * (crop - minimum) / span


def ct_ssim(left, right, scale):
    def smooth(data):
        return gaussian_filter(data, sigma=1.5, radius=5, mode="constant", cval=0.)

    mean_x, mean_y = smooth(left), smooth(right)
    var_x = smooth(left ** 2) - mean_x ** 2
    var_y = smooth(right ** 2) - mean_y ** 2
    covariance = smooth(left * right) - mean_x * mean_y
    c1, c2 = (.01 * scale) ** 2, (.03 * scale) ** 2
    return float(np.mean((2 * mean_x * mean_y + c1) * (2 * covariance + c2)
                         / ((mean_x ** 2 + mean_y ** 2 + c1) * (var_x + var_y + c2))))


def reconstruction_metrics(prediction, truth, ct, args):
    validate_pair(prediction, truth)
    if prediction.ndim != 2 or min(prediction.shape) < 11:
        raise ValueError("Reconstruction metrics require 2D images at least 11 by 11 pixels.")

    if ct and args.ct_protocol == "normalized-255":
        left, right = ct_normalized_crop(prediction), ct_normalized_crop(truth)
        scale, units = 255., "per-image normalized 0-255"
        ssim = ct_ssim(left, right, scale)
        region = "center_256x256"
    else:
        left, right = prediction.astype(np.float64), truth.astype(np.float64)
        if ct:
            scale, offset, units = 3000., -1000., "HU"
        else:
            scale, offset = args.data_range or float(right.max()), 0.
            units = "reference-normalized MRI" if args.mri_scale == "reference_max" else "source MRI units"
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("A positive reference data range is required; specify --data-range for zero-valued MRI references.")
        ssim = structural_similarity((right - offset) / scale, (left - offset) / scale, data_range=1.,
                                     gaussian_weights=True, sigma=1.5, use_sample_covariance=False, win_size=11)
        region = "full_exported_image"

    mse = float(np.mean((left - right) ** 2))
    divisor = scale if not ct and args.mri_scale == "reference_max" else 1.
    metrics = dict(psnr=math.inf if mse == 0 else 10 * math.log10(scale ** 2 / mse), ssim=float(ssim),
                   rmse=math.sqrt(mse) / divisor, data_range=scale, rmse_units=units, evaluation_region=region)
    if ct:
        metrics["ct_protocol"] = args.ct_protocol
    return metrics


def segmentation_metrics(prediction, truth, spacing):
    validate_pair(prediction, truth)
    prediction, truth = prediction.astype(bool), truth.astype(bool)
    left, right = int(prediction.sum()), int(truth.sum())
    if not left and not right:
        return dict(dsc=math.nan, assd=math.nan, jc=math.nan)
    intersection = int((prediction & truth).sum())
    distance = math.inf
    if left and right:
        structure = generate_binary_structure(prediction.ndim, 1)
        a = prediction ^ binary_erosion(prediction, structure=structure, border_value=0)
        b = truth ^ binary_erosion(truth, structure=structure, border_value=0)
        distance = .5 * (distance_transform_edt(~b, sampling=spacing)[a].mean()
                          + distance_transform_edt(~a, sampling=spacing)[b].mean())
    return dict(dsc=200. * intersection / (left + right), assd=float(distance),
                jc=intersection / (left + right - intersection))


def average(values):
    data = np.asarray(values, dtype=float)
    data = data[~np.isnan(data)]
    return float(data.mean()) if len(data) else math.nan


def summarize(rows, keys, metrics, ddof):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k, "") for k in keys)].append(row)
    result = []
    for values, samples in sorted(groups.items(), key=lambda x: str(x[0])):
        row = dict(zip(keys, values), n=len(samples))
        for metric in metrics:
            data = np.asarray([s.get(metric, math.nan) for s in samples], dtype=float)
            data = data[~np.isnan(data)]
            row.update({metric + "_mean": average(data), metric + "_std": float(data.std(ddof=ddof)) if len(data) > ddof and np.isfinite(data).all() else math.nan,
                        metric + "_n": len(data)})
        result.append(row)
    return result


def percentile_intervals(rows, keys, metrics, resamples, seed, ddof):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key, "") for key in keys)].append(row)

    output = []
    for key, samples in sorted(groups.items()):
        subjects = [str(row.get("case_id") or "").strip() for row in samples]
        if any(not subject for subject in subjects):
            raise ValueError(f"Each test image needs its patient/subject case_id for bootstrap: {key}")
        _, index = np.unique(subjects, return_inverse=True)
        images_per_subject = np.bincount(index)
        n_subjects = len(images_per_subject)
        data = np.asarray([[float(row[metric]) for metric in metrics] for row in samples], dtype=float)
        finite = np.isfinite(data).all(axis=0)
        bounds = np.full((2, len(metrics)), np.nan)
        if n_subjects > 1 and finite.any():
            sums = np.zeros((n_subjects, finite.sum()))
            np.add.at(sums, index, data[:, finite])
            rng = np.random.default_rng(seed)
            means = np.empty((resamples, finite.sum()))
            chunk_size = max(1, min(512, 1_000_000 // n_subjects))
            for start in range(0, resamples, chunk_size):
                stop = min(start + chunk_size, resamples)
                drawn = rng.integers(0, n_subjects, size=(stop - start, n_subjects))
                means[start:stop] = sums[drawn].sum(axis=1) / images_per_subject[drawn].sum(axis=1)[:, None]
            bounds[:, finite] = np.percentile(means, (2.5, 97.5), axis=0, method="linear")

        for i, metric in enumerate(metrics):
            valid = finite[i]
            status = "ok" if valid and n_subjects > 1 else ("nonfinite_metric" if not valid else "one_subject")
            output.append(dict(zip(keys, key), metric=metric, n_images=len(samples), n_subjects=n_subjects,
                               mean=float(data[:, i].mean()) if valid else "",
                               sd=float(data[:, i].std(ddof=ddof)) if valid and len(samples) > ddof else "",
                               ci_95_low=float(bounds[0, i]) if status == "ok" else "",
                               ci_95_high=float(bounds[1, i]) if status == "ok" else "",
                               resamples=resamples if status == "ok" else 0, seed=seed, status=status))
    return output


def archived_metric_rows(paths, clients, required_metrics):
    rows, seen = [], set()
    for path in paths:
        for row in read_csv(path):
            if int(row["client"]) not in clients:
                continue
            for metric in required_metrics:
                if not row.get(metric, "").strip():
                    raise ValueError(f"Metric CSV lacks a {metric} value: {path}.")
                row[metric] = float(row[metric])
            method = row.get("method", "").strip()
            source = row.get("source") or row.get("result") or row.get("image_id")
            if source:
                identity = (method, int(row["client"]), row.get("case_id"), source, row.get("slice"),
                            row.get("ct_protocol"), row.get("rmse_units"))
                if identity in seen:
                    raise ValueError(f"Duplicate method/client/image in metric CSV: {identity}")
                seen.add(identity)
            row.update(method=method, client=int(row["client"]))
            rows.append(row)
    return rows


def roi_mask(value, shape, args):
    if value.startswith("["):
        bounds = json.loads(value)
        if len(bounds) != 4 or any(not isinstance(v, int) for v in bounds):
            raise ValueError("ROI bounds must be four integers.")
        y0, y1, x0, x1 = bounds
        if not (0 <= y0 < y1 <= shape[0] and 0 <= x0 < x1 <= shape[1]):
            raise ValueError("ROI rectangles use [y0,y1,x0,x1] with exclusive upper bounds.")
        result = np.zeros(shape, dtype=bool)
        result[y0:y1, x0:x1] = True
    else:
        result = load_array(resolved(value, args.data_root))[0] > 0
    if result.shape != shape or not result.any():
        raise ValueError("ROI masks must be nonempty and match the exported image grid.")
    return result


def cnr(image, tissue, background):
    contrast = abs(float(image[tissue].mean() - image[background].mean()))
    noise = float(image[background].std())
    return contrast / noise if noise else math.inf if contrast else math.nan


@lru_cache(maxsize=32)
def fixed_order_run(results):
    config = results.parent / "config.json"
    if not config.is_file():
        return False
    return json.loads(config.read_text(encoding="utf-8-sig")).get("arguments", {}).get("fixed_order", False)


def ct_method(path, data, item, prediction_key):
    if prediction_key == "fbp":
        return "FBP"
    mode = data.get("training_mode", item.get("training_mode", "cudircl"))
    setup = int(data.get("backbone_setup", item.get("backbone_setup", 1)))
    if mode == "cl-si":
        return "CL-SI"
    if mode not in {"cudircl", "fully-shared"}:
        return str(mode)
    fixed = data.get("fixed_order", item.get("fixed_order"))
    if fixed is None:
        results = next((parent for parent in path.parents if parent.name == "results"), None)
        fixed = results is not None and fixed_order_run(results)
    fixed = bool(fixed)
    if mode == "fully-shared":
        return "Fully Shared (Fixed Order)" if fixed else "Fully Shared"
    name = "Fixed Order" if fixed else "CUDIRCL"
    return name if setup == 1 else f"{name} (Setup {setup})"


def mat_samples(args, refs):
    records, seen = [], set()
    root = Path(args.results)
    for path in [root] if root.is_file() else sorted(root.rglob("*.mat")):
        data = loadmat(path, simplify_cells=True)
        if "output" not in data:
            continue
        item = json.loads(data["metadata"]) if "metadata" in data else {k: data[k] for k in ("client", "data_client", "model_client", "case_id", "source_path") if k in data}
        client = int(item.get("client", item.get("data_client", -1)))
        if client not in args.clients:
            continue
        privacy = item.get("task") == "T7" or {"run", "mode"} <= item.keys()
        if (args.task == "T4" and privacy) or (args.task == "T7" and not privacy):
            continue
        if args.task in {"T1", "T6"} and str(data.get("units", "HU")).upper() != "HU":
            raise ValueError(f"CT reconstruction exports must use HU: {path}")
        item["client"] = client
        method = args.method
        if args.task in {"T1", "T6"} and not method:
            method = ct_method(path, data, item, args.prediction_key)
        identity = (client, str(item.get("case_id", "")), str(item.get("source_path", item.get("source", item.get("path", "")))),
                    item.get("slice", ""), item.get("model_client", ""), item.get("run", ""), item.get("mode", ""), method)
        if identity in seen:
            raise ValueError(f"Duplicate exported sample: {path}")
        seen.add(identity)
        row = dict(method=method, client=client, case_id=item.get("case_id", ""), result=str(path.resolve()),
                   source=identity[2], slice=item.get("slice", ""))
        prediction_key = args.prediction_key if args.task in {"T1", "T2", "T6"} else "output"
        if prediction_key not in data:
            raise ValueError(f"Missing prediction field {prediction_key}: {path}")
        prediction = np.asarray(data[prediction_key])
        if prediction.ndim != 2:
            raise ValueError(f"Expected an exported 2D result, got {prediction.shape}: {path}")
        if args.task == "T1_denoising":
            entry = refs.find(item)
            tissue, background = [roi_mask(entry[k], prediction.shape, args) for k in ("tissue_roi", "background_roi")]
            if np.any(tissue & background) or not np.isfinite(prediction).all():
                raise ValueError("Tissue/background ROIs must be disjoint and predictions finite.")
            row.update(model_client=int(item["model_client"]), data_client=client, cnr=cnr(prediction, tissue, background),
                       input_cnr=cnr(np.asarray(data["low_dose"]), tissue, background))
        elif args.task in {"T1", "T2", "T6"}:
            key = "target" if args.task == "T2" else "ndct"
            if key in data:
                truth, source = np.asarray(data[key]), "embedded " + key
            else:
                truth, _, _, source = reference(refs.find(item), item, prediction, args)
            row.update(reference=source, **reconstruction_metrics(prediction, truth, args.task != "T2", args))
        else:
            entry = refs.find(item)
            truth, _, _, source = reference(entry, item, prediction, args)
            validate_pair(prediction, truth)
            if not np.isin(prediction, (0, 1)).all() or not np.isin(truth, (0, 1, 2, 255)).all():
                raise ValueError("Prostate predictions must be binary; references use 0/1, 0/255, or 0/1/2 zones.")
            row.update(reference=source, distance_unit="pixel",
                       **segmentation_metrics(prediction, truth > 0, spacing=None))
            if args.task == "T7":
                row.update(run=int(item["run"]), mode=item["mode"])
        records.append(row)
    return records


def checked_spacing(spacing, dimensions):
    value = tuple(spacing) if spacing is not None else (1.,) * dimensions
    if len(value) != dimensions or not np.isfinite(value).all() or min(value) <= 0:
        raise ValueError("Spacing must provide one positive value per array axis.")
    return value


def ct_segmentation(args, refs):
    rows, seen = [], set()
    suffix = "*.nii.gz" if args.space == "native" else "*.npz"
    for path in sorted(Path(args.results).rglob(suffix)):
        sidecar = Path(str(path)[:-7] + ".json") if args.space == "native" else path.with_suffix(".json")
        if not sidecar.exists():
            continue
        info = json.loads(sidecar.read_text(encoding="utf-8"))
        if "label_map" not in info or int(info["client"]) not in args.clients:
            continue
        client = int(info["client"])
        identity = (client, info["case_id"], info["source_path"])
        if identity in seen:
            raise ValueError(f"Duplicate segmentation case: {identity}")
        seen.add(identity)
        prediction, spacing, affine = load_array(str(path), "segmentation" if args.space == "preprocessed" else "")
        if prediction.ndim != 3:
            raise ValueError(f"T3 requires exported 3D segmentation volumes: {path}")
        truth, reference_spacing, reference_affine, source = reference(refs.find(info), info, prediction, args)
        validate_pair(prediction, truth)
        if affine is not None and reference_affine is not None and not np.allclose(affine, reference_affine, atol=1e-4):
            raise ValueError("Native prediction and reference affines differ; supply registered labels on the same grid.")
        if affine is not None:
            directions = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
            if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
                raise ValueError("ASSD requires an orthogonal voxel grid; resample sheared native grids before evaluation.")
        spacing = checked_spacing(args.spacing or spacing or reference_spacing, prediction.ndim)
        if reference_spacing is not None and not np.allclose(spacing, reference_spacing, atol=1e-4):
            raise ValueError("Prediction/reference voxel spacing differs.")
        labels = [int(info["label_map"][organ]) for organ in ORGANS]
        entry = refs.find(info)
        truth_labels = list(numbers(entry["label_ids"])) if entry.get("label_ids") else args.label_ids or labels
        if len(truth_labels) != 6 or len(set(truth_labels)) != 6 or min(truth_labels) < 1 or any(v != int(v) for v in truth_labels):
            raise ValueError("CT reference label IDs must identify six distinct foreground classes.")
        if not np.isin(prediction, [0, *labels]).all() or not np.equal(truth, np.rint(truth)).all() or (truth < 0).any():
            raise ValueError("Unexpected prediction labels or noninteger CT reference labels.")
        scores = {organ: segmentation_metrics(prediction == left, truth == right, spacing=None)
                  for organ, left, right in zip(ORGANS, labels, truth_labels)}
        scores["kidneys"] = {metric: average([scores["kidney_left"][metric], scores["kidney_right"][metric]]) for metric in ("dsc", "assd", "jc")}
        scores["mean"] = {metric: average([scores[organ][metric] for organ in ("kidneys", *ORGANS[2:])]) for metric in ("dsc", "assd", "jc")}
        for organ, metrics in scores.items():
            rows.append(dict(method=args.method, client=client, case_id=info["case_id"], result=str(path.resolve()),
                             reference=source, organ=organ, distance_unit="voxel", **metrics))
    return rows


def cell_id(value):
    value = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {name + "s": i for i, name in enumerate(CELLS)} | {name: i for i, name in enumerate(CELLS)}
    aliases.update(ig=5, immature_granulocytes=5)
    return aliases[value] if value in aliases else int(value)


def classification(args, refs):
    root = Path(args.results)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("client*.csv") if p.parent.name == "results")
    rows, groups, seen = [], defaultdict(list), set()
    for path in files:
        for item in read_csv(path):
            client, fold = int(item["client"]), int(item["fold"])
            if client not in args.clients:
                continue
            identifier = item["image_id"]
            if identifier in seen or fold not in range(5):
                raise ValueError(f"Repeated original image or invalid fold: {identifier}")
            seen.add(identifier)
            pair = (2 * (client - 21), 2 * (client - 21) + 1)
            target = item.get("global_target", "")
            if target == "":
                entry = refs.find(item)
                target = entry.get("global_target", "") or entry.get("label", "")
            target = cell_id(target)
            probabilities = np.asarray([float(item["probability_0"]), float(item["probability_1"])])
            if target not in pair or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1, atol=1e-5):
                raise ValueError(f"Invalid cell labels or probabilities: {identifier}")
            if item.get("local_target", "") != "" and int(item["local_target"]) != pair.index(target):
                raise ValueError(f"Local/global reference class mapping differs: {identifier}")
            predicted = int(item["predicted_local"])
            if predicted != int(probabilities.argmax()) or int(item["predicted_global"]) != pair[predicted]:
                raise ValueError(f"Prediction/probability/class mapping differs: {identifier}")
            if item.get("predicted_name", "") and item["predicted_name"] != CELLS[pair[predicted]]:
                raise ValueError(f"Predicted cell name differs from its global class: {identifier}")
            row = dict(method=args.method, client=client, fold=fold, image_id=identifier, target=pair.index(target),
                       predicted=predicted, probability_1=probabilities[1], positive_class=CELLS[pair[1]])
            rows.append(row)
            groups[client, fold].append(row)
    metrics, curves, interpolated = [], [], defaultdict(list)
    grid = np.linspace(0, 1, 1001)
    for (client, fold), items in sorted(groups.items()):
        target, prediction, probability = [np.asarray([item[k] for item in items]) for k in ("target", "predicted", "probability_1")]
        score = math.nan
        if len(np.unique(target)) == 2:
            fpr, tpr, thresholds = roc_curve(target, probability, pos_label=1, drop_intermediate=False)
            score = float(roc_auc_score(target, probability))
            curves.extend(dict(client=client, fold=fold, fpr=x, tpr=y, threshold=t) for x, y, t in zip(fpr, tpr, thresholds))
            values = np.interp(grid, fpr, tpr)
            values[0], values[-1] = 0., 1.
            interpolated[client].append(values)
        metrics.append(dict(method=args.method, client=client, fold=fold, images=len(items), acc=100. * float((target == prediction).mean()), auc=score))
    if not args.allow_partial and any({fold for c, fold in groups if c == client} != set(range(5)) for client in {c for c, _ in groups}):
        raise ValueError("T5 evaluation requires all five test folds; use --allow-partial for an explicit subset.")
    mean_curves = []
    for client, values in interpolated.items():
        mean = np.mean(values, axis=0)
        deviation = np.std(values, axis=0, ddof=args.ddof) if len(values) > args.ddof else np.full_like(grid, np.nan)
        mean_curves.extend(dict(client=client, fpr=x, tpr_mean=y, tpr_std=s) for x, y, s in zip(grid, mean, deviation))
    write_csv(Path(args.output) / "fold_metrics.csv", metrics)
    write_csv(Path(args.output) / "roc.csv", curves)
    write_csv(Path(args.output) / "roc_mean.csv", mean_curves)
    summary = summarize(metrics, ("method", "client"), ("acc", "auc"), args.ddof)
    for row in summary:
        values = interpolated.get(row["client"], [])
        row["mean_roc_auc"] = float(auc(grid, np.mean(values, axis=0))) if values else math.nan
    return rows, summary


def ratings(args):
    rows, seen = [], set()
    for item in read_csv(args.ratings):
        identity = (item["method"], item.get("client", ""), item["image_id"], item["reader_id"])
        if identity in seen:
            raise ValueError(f"Repeated reader/image rating: {identity}")
        seen.add(identity)
        row = dict(method=item["method"], client=item.get("client", ""), image_id=item["image_id"], reader_id=item["reader_id"])
        for metric in ("noise_reduction", "structure_preservation", "overall_quality"):
            value = float(item[metric])
            if not 1 <= value <= 5:
                raise ValueError("Subjective ratings must lie between 1 and 5.")
            row[metric] = value
        rows.append(row)
    return rows, summarize(rows, ("method",), ("noise_reduction", "structure_preservation", "overall_quality"), args.ddof)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate exported CUDIRCL predictions independently of training/testing")
    parser.add_argument("task", choices=(*CLIENTS, "ratings"))
    parser.add_argument("--results", default="", help="Export directory or a single MAT/CSV result")
    parser.add_argument("--metric-samples", nargs="+", help="Existing per-image metrics CSVs for CT/MRI bootstrap; require original case_id")
    parser.add_argument("--references", default="", help="CSV: client,case_id,reference; source/image identifies slices; CT references use HU; original mask manifests accepted")
    parser.add_argument("--rois", default="", help="CNR CSV: client,source_path,tissue_roi,background_roi; rectangles are JSON [y0,y1,x0,x1] or mask paths")
    parser.add_argument("--ratings", default="", help="CSV: method,reader_id,image_id,noise_reduction,structure_preservation,overall_quality; optional client")
    parser.add_argument("--data-root", default=".", help="Base directory for reference, source and ROI paths in CSV files")
    parser.add_argument("--output", required=True)
    parser.add_argument("--clients", nargs="+", type=int)
    parser.add_argument("--method", help="Override the method label inferred from CT exports. Other tasks default to CUDIRCL.")
    parser.add_argument("--reference-key", default="", help="Optional array key for external MAT/NPZ/HDF5 references")
    parser.add_argument("--prediction-key", default="output", help="Reconstruction field to evaluate; use fbp or initial for input baselines")
    parser.add_argument("--space", choices=("native", "preprocessed"), default="native", help="T3 exported volume space")
    parser.add_argument("--label-ids", nargs=6, type=int, help="T3 reference IDs: left kidney,right kidney,liver,spleen,pancreas,stomach; default exported IDs")
    parser.add_argument("--spacing", nargs="+", type=float,
                        help="Physical spacing in mm in array-axis order. T3 checks the grid but reports ASSD in voxels. "
                             "T4/T7 ignore physical spacing and always report ASSD in pixels.")
    parser.add_argument("--ct-protocol", choices=tuple(CT_PROTOCOLS), default="normalized-255",
                        help="T1/T6 metrics: centered 256x256 normalized to 0-255 (default) or full-image fixed HU range")
    parser.add_argument("--mri-scale", choices=("reference_max", "source"), default="reference_max", help="T2 RMSE: shared reference-maximum normalization or exported source units")
    parser.add_argument("--bootstrap", action="store_true", help="Subject-level percentile bootstrap confidence intervals for reconstruction metrics")
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--data-range", type=float, help="T2 shared reference intensity range; default reference maximum")
    parser.add_argument("--ddof", type=int, choices=(0, 1), default=0)
    parser.add_argument("--allow-partial", action="store_true", help="Allow a subset of T5 folds or T7 runs/modes")
    args = parser.parse_args(argv)
    if args.method is None and args.task not in {"T1", "T6"}:
        args.method = "CUDIRCL"
    if args.task == "ratings" and not args.ratings:
        parser.error("Provide --ratings for the ratings task.")
    if args.task != "ratings" and not (args.results or args.metric_samples):
        parser.error("Provide --results for a task or --metric-samples for a reconstruction bootstrap.")
    if args.metric_samples and (args.results or not args.bootstrap or args.task not in BOOTSTRAP_METRICS):
        parser.error("--metric-samples requires a reconstruction task and --bootstrap. Supply CSVs or --results.")
    if args.bootstrap and (args.task not in BOOTSTRAP_METRICS or args.bootstrap_resamples < 1 or args.bootstrap_seed < 0):
        parser.error("Bootstrap requires T1, T2, or T6, a positive resample count and a nonnegative seed.")
    if args.task == "T1_denoising" and not args.rois:
        parser.error("Real CT denoising needs --rois; low-dose images are not normal-dose references.")
    if args.task in {"T3", "T4", "T7"} and not args.references:
        parser.error("Segmentation evaluation needs --references with true labels.")
    if args.data_range is not None and (not math.isfinite(args.data_range) or args.data_range <= 0):
        parser.error("data-range must be positive and finite.")
    args.clients = args.clients or list(CLIENTS.get(args.task, ()))
    if args.task in CLIENTS and not set(args.clients) <= set(CLIENTS[args.task]):
        parser.error("Selected clients do not belong to this task.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    refs = References(args.rois if args.task == "T1_denoising" else args.references, args.data_root)
    if args.task == "T5":
        rows, summary = classification(args, refs)
    elif args.task == "ratings":
        rows, summary = ratings(args)
    else:
        if args.metric_samples:
            rows = archived_metric_rows(args.metric_samples, args.clients, BOOTSTRAP_METRICS[args.task])
        else:
            rows = ct_segmentation(args, refs) if args.task == "T3" else mat_samples(args, refs)
        keys = ("method", "client")
        if args.task == "T1_denoising":
            keys, metrics = ("method", "data_client", "model_client"), ("cnr", "input_cnr")
        elif args.task in BOOTSTRAP_METRICS:
            keys, metrics = (*keys, "rmse_units"), ("psnr", "ssim", "rmse")
            if args.task in {"T1", "T6"}:
                keys = (*keys, "ct_protocol")
            if args.metric_samples:
                metrics = BOOTSTRAP_METRICS[args.task]
        else:
            keys, metrics = (*keys, "distance_unit"), ("dsc", "assd", "jc")
        if args.task == "T3":
            keys = (*keys, "organ")
        if args.task == "T7":
            cohorts = defaultdict(dict)
            for row in rows:
                key = (row["mode"], row["run"])
                if key[0] not in {"dp", "no_dp"} or key[1] not in range(5):
                    raise ValueError("T7 modes are dp/no_dp and run IDs are 0 through 4.")
                cohorts[row["client"]].setdefault(key, set()).add((row["case_id"], row["source"]))
            for client, samples in cohorts.items():
                if not args.allow_partial and set(samples) != {(mode, run) for mode in ("dp", "no_dp") for run in range(5)}:
                    raise ValueError("T7 requires both modes and five repetitions; use --allow-partial for a subset.")
                if any(items != next(iter(samples.values())) for items in samples.values()):
                    raise ValueError(f"T7 test cohorts differ across runs/modes for client {client}.")
            per_run = summarize(rows, (*keys, "mode", "run"), metrics, args.ddof)
            write_csv(output / "run_metrics.csv", per_run)
            means = [{**row, **{metric: row[metric + "_mean"] for metric in metrics}} for row in per_run]
            summary = summarize(means, (*keys, "mode"), metrics, args.ddof)
        else:
            summary = summarize(rows, keys, metrics, args.ddof)
        if args.task in BOOTSTRAP_METRICS:
            if args.bootstrap and rows:
                intervals = percentile_intervals(rows, keys, BOOTSTRAP_METRICS[args.task], args.bootstrap_resamples,
                                                 args.bootstrap_seed, args.ddof)
                write_csv(output / "subject_bootstrap_ci.csv", intervals)
            client_means = [{**row, **{metric: row[metric + "_mean"] for metric in metrics}} for row in summary]
            average_keys = tuple(key for key in keys if key != "client")
            write_csv(output / "client_average.csv", summarize(client_means, average_keys, metrics, args.ddof))
        if args.task == "T1_denoising":
            matrix = [{"data_client": client, **{f"model{row['model_client']}": row["cnr_mean"] for row in summary if row["data_client"] == client}} for client in sorted({r["data_client"] for r in summary})]
            write_csv(output / "cnr_matrix.csv", matrix)
    if not rows:
        raise ValueError("No compatible exported test predictions or ratings found.")
    write_csv(output / "samples.csv", rows)
    write_csv(output / "summary.csv", summary)
    ct_scale = (CT_PROTOCOLS[args.ct_protocol] if args.task in {"T1", "T6"} else None)
    if args.metric_samples:
        ct_scale = "Metric values supplied as CSV; see per-image protocol labels."
    protocol = dict(arguments=vars(args), ct_scale=ct_scale,
                    ssim="11x11 Gaussian, sigma=1.5, population covariance; normalized-255 uses zero-padded borders", dsc_units="percent", jc_units="fraction", assd="mean of two directed surface-distance means, connectivity=1",
                    nifti_units="meter/micron converted to mm; unspecified NIfTI units assumed mm", roc_averaging="equal fold weights; linear interpolation on 1001 FPR points",
                    empty_masks="both empty: undefined; one empty: DSC/JC=0, ASSD=infinity", mri_scaling="prediction and reference share the same reference-derived scale",
                    classification="local class 1 is positive; ACC/AUC summarized across folds", t7="summarized across independent per-run means; no privacy budget calculation")
    if args.task == "T3":
        protocol["assd_units"] = "voxels"
    elif args.task in {"T4", "T7"}:
        protocol["assd_units"] = "pixels"
    if args.bootstrap:
        protocol["bootstrap"] = dict(unit="case_id within method and client", estimator="mean across resampled images",
                                     percentiles=[2.5, 97.5], percentile_method="linear",
                                     draws=args.bootstrap_resamples, seed=args.bootstrap_seed,
                                     one_subject="interval left empty")
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evaluated {len(rows)} records; saved metrics to {output.resolve()}")


if __name__ == "__main__":
    main()
