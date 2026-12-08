"""Compare two 3D preprocessing paths with the same saved Dynamic-SLSQP model."""

import csv
import gc
import hashlib
import importlib
import json
import os
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PACKAGE = Path(os.environ.get("DYNAMIC_SLSQP_REFERENCE_ARCHIVE", HERE.parent / "论文实验结果11.27")).resolve()
CHAPTER = PACKAGE / "03_四节主模型重跑"
MAIN = CHAPTER / "results" / "00_main"
CODE = PACKAGE / "主模型发布代码" / "model_640"
MANIFEST = json.loads((PACKAGE / "SHA256_manifest.json").read_text(encoding="utf-8-sig"))
SPLITS = ("val", "test")
MODES = ("original", "skip_invalid")


def verified(path):
    relative = path.relative_to(PACKAGE).as_posix()
    expected = MANIFEST[relative]
    assert path.stat().st_size == expected["bytes"], relative
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    assert digest.hexdigest() == expected["sha256"], relative
    return path


def set_archive_compatibility():
    """Read the original NumPy 2 pickle layout in the local NumPy 1 process."""
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        return "native"

    from joblib import numpy_pickle
    from numpy.random import _pickle as numpy_random_pickle

    for suffix in ("", ".multiarray", ".numeric", "._multiarray_umath", ".umath"):
        sys.modules["numpy._core" + suffix] = importlib.import_module("numpy.core" + suffix)

    def bit_generator(value="MT19937"):
        cls = value if isinstance(value, type) else numpy_random_pickle.BitGenerators[value]
        return cls()

    def generator(value="MT19937", constructor=bit_generator):
        core = value if isinstance(value, np.random.BitGenerator) else constructor(value)
        return np.random.Generator(core)

    numpy_random_pickle.__bit_generator_ctor = bit_generator
    numpy_random_pickle.__generator_ctor = generator

    class InferenceUnpickler(numpy_pickle.NumpyUnpickler):
        dispatch = numpy_pickle.NumpyUnpickler.dispatch.copy()

        def load_build(self):
            if isinstance(self.stack[-2], np.random.BitGenerator) and isinstance(self.stack[-1], tuple):
                self.stack[-1] = self.stack[-1][0]
            super().load_build()

        dispatch[pickle.BUILD[0]] = load_build

    numpy_pickle.NumpyUnpickler = InferenceUnpickler
    return "NumPy 2 pickle compatibility in this inference process"


def read_raw(split, metadata, archived_targets):
    csv_path = verified(CHAPTER / "source" / "data" / f"{split}.csv")
    rel = csv_path.relative_to(PACKAGE).as_posix()
    assert MANIFEST[rel]["sha256"] == metadata["input_sha256"][split]
    frame = pd.read_csv(csv_path, float_precision="round_trip")
    y = frame["mouse_intravenous_LD50"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(y, archived_targets, rtol=0, atol=1e-14)
    cache = verified(CHAPTER / "raw_feature_cache" / f"v40_etkdg_3dmlp_{split}.pt")
    reconstruct = np.core.multiarray._reconstruct
    allowed = [reconstruct, (reconstruct, "numpy._core.multiarray._reconstruct"), np.ndarray, np.dtype]
    allowed.extend({type(np.dtype(t)) for t in (np.float16, np.float32, np.float64, np.int32, np.int64)})
    with torch.serialization.safe_globals(allowed):
        features = torch.load(cache, map_location="cpu", weights_only=True)
    assert tuple(a.shape for a in features) == tuple((len(y), d) for d in (384, 10, 167, 1024, 23))
    assert np.isin(features[4][:, -1], (0.0, 1.0)).all()
    return features, archived_targets


def skip_invalid_zscore(raw, phys_scaler, desc_scaler):
    chem, phys, maccs, fp, desc3d = raw
    valid = desc3d[:, -1] >= 0.5
    result = desc3d.copy()
    result[:, :22] = 0.0
    if np.any(valid):
        result[valid, :22] = desc_scaler.transform(desc3d[valid, :22])
    return chem, phys_scaler.transform(phys), maccs, fp, result


def metric_values(y, pred):
    residual = pred - y
    squared_error = float(np.dot(residual, residual))
    mse = squared_error / len(y)
    return {"MSE": mse, "MAE": float(np.abs(residual).mean()), "RMSE": float(np.sqrt(mse)),
            "R2": 1.0 - squared_error / float(np.square(y - y.mean()).sum())}


def maximum_difference(left, right):
    return float(np.max(np.abs(left - right)))


def main():
    sys.dont_write_bytecode = True
    for name in ("main_model.py", "concat_head.py", "predict_new.py", "run.py",
                 "prepare_data.py", "runtime_artifacts.py"):
        verified(CODE / name)
    sys.path.insert(0, str(CODE))
    import main_model as base
    from concat_head import ConcatMLP, predict_head
    from predict_new import extract_concat_features

    base.Config.DEVICE = torch.device("cpu")
    torch.set_num_threads(2)
    compatibility = set_archive_compatibility()
    meta = json.loads(verified(MAIN / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["head_seed_base"] == 1024 and meta["head_seed_rule"] == "fixed_per_fold"
    names = meta["candidate_names"]
    assert names == ["ConcatMLP_640", "Ridge", "Bayes", "Elastic", "GBR", "RF", "ET", "KNN"]
    with np.load(verified(MAIN / "cross_fitted_arrays.npz"), allow_pickle=False) as archive:
        archived = {name: archive[name] for name in
                    ("weights", "y_val", "y_test", "val_candidates", "test_candidates",
                     "dynamic_val", "dynamic_test")}
    weight_frame = pd.read_csv(verified(MAIN / "dynamic_weights.csv"), float_precision="round_trip")
    weights = weight_frame["weight"].to_numpy()
    assert weight_frame["model"].tolist() == names
    np.testing.assert_allclose(weights, archived["weights"], rtol=0, atol=1e-15)
    raw = {split: read_raw(split, meta, archived[f"y_{split}"]) for split in SPLITS}
    totals = {(split, mode): np.zeros((len(raw[split][1]), len(names))) for split in SPLITS for mode in MODES}
    fold_checks = []
    for fold in range(1, 6):
        print(f"Fold {fold}/5: loading the saved seed-1024 model", flush=True)
        location = MAIN / "saved_run" / "MSformer3DMLP" / f"fold_{fold}"
        prep = joblib.load(verified(location / "preprocessors.joblib"))
        record = next(r for r in meta["folds"] if r["fold"] == fold)
        assert record["head_seed"] == 1024
        nets = []
        for seed in meta["base_seeds"]:
            epoch = record["selected_epochs"][str(seed)]
            net = base.MSformer3DMLP(base.Config).eval()
            net.load_state_dict(torch.load(verified(location / f"seed_{seed}_epoch_{epoch}.pth"),
                                           map_location="cpu", weights_only=True))
            nets.append(net)
        saved = torch.load(verified(MAIN / f"concat_head_fold_{fold}.pth"), map_location="cpu", weights_only=True)
        assert saved["fold"] == fold and saved["seed"] == 1024 and saved["epochs"] == 50
        head = ConcatMLP().eval()
        head.load_state_dict(saved["state_dict"])
        regressors = joblib.load(verified(MAIN / f"fold_{fold}_traditional_models.joblib"))
        assert len(regressors) == 7
        for regressor in regressors:
            estimator = regressor.steps[-1][1]
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = 1
        for split, (arrays, y) in raw.items():
            transformed = (
                base.transform_data(arrays, np.arange(len(y)), prep["phys_scaler"], prep["desc_scaler"]),
                skip_invalid_zscore(arrays, prep["phys_scaler"], prep["desc_scaler"]),
            )
            equality = all(np.array_equal(a, b) for a, b in zip(*transformed))
            assert equality, (fold, split, "different network input")
            predictions = []
            for mode, data in zip(MODES, transformed):
                x = extract_concat_features(data, nets)
                candidates = np.column_stack([
                    predict_head(head, x, prep["label_transformer"], base.Config.DEVICE),
                    *(base.predict_ml_pld50(regressor, x, prep["label_transformer"]) for regressor in regressors),
                ])
                assert candidates.shape == (len(y), len(names)) and np.isfinite(candidates).all()
                totals[split, mode] += candidates / 5
                predictions.append(candidates)
            diff = maximum_difference(*predictions)
            fold_checks.append({"fold": fold, "split": split, "inputs_exactly_equal": equality,
                                "max_abs_candidate_prediction_difference": diff})
            print(f"  {split}: both modes predicted {len(y)} rows, max candidate difference {diff:.16g}", flush=True)
        del nets, head, regressors
        gc.collect()
    all_metrics = []
    summary = {
        "model": "Dynamic-SLSQP", "mlp_seed": 1024, "mlp_epochs": 50, "folds": 5,
        "inference_only": True, "change": "Skip StandardScaler.transform for invalid 3D rows and leave zeros",
        "local_environment": {"numpy": np.__version__, "sklearn": sklearn.__version__,
                              "torch": str(torch.__version__), "device": "cpu", "archive_loading": compatibility},
        "fold_checks": fold_checks, "splits": {},
    }
    for split, (arrays, y) in raw.items():
        original, skipped = [totals[split, mode] for mode in MODES]
        original_pred, skipped_pred = original @ weights, skipped @ weights
        d = skipped_pred - original_pred
        history_pred = archived[f"dynamic_{split}"]
        known = archived[f"{split}_candidates"]
        summary["splits"][split] = {
            "samples": len(y), "invalid_3d_samples": int((arrays[4][:, -1] == 0).sum()),
            "max_abs_ab_final_difference": maximum_difference(original_pred, skipped_pred),
            "max_abs_ab_candidate_difference": maximum_difference(original, skipped),
            "ab_changed_prediction_rows": int(np.count_nonzero(d)),
            "max_abs_replay_vs_archived_final_difference": maximum_difference(history_pred, skipped_pred),
            "max_abs_replay_vs_archived_candidate_differences":
                dict(zip(names, np.abs(known - skipped).max(axis=0).tolist())),
        }
        for mode, pred in (("original", original_pred), ("skip_invalid", skipped_pred), ("archived_run", history_pred)):
            all_metrics.append({"split": split, "mode": mode, **metric_values(y, pred)})
        pd.DataFrame({
            "row": np.arange(1, len(y) + 1), "valid_3d": arrays[4][:, -1].astype(int), "y_true": y,
            "original_pred_pLD50": original_pred, "skip_invalid_pred_pLD50": skipped_pred,
            "skip_minus_original": d,
        }).to_csv(HERE / f"{split}_prediction_comparison.csv", index=False, encoding="utf-8-sig")
    with (HERE / "metrics_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "mode", "MSE", "MAE", "RMSE", "R2"])
        writer.writeheader()
        writer.writerows(all_metrics)
    summary["metrics"] = all_metrics
    (HERE / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["splits"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
