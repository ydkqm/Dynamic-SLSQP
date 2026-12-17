"""Checked input-feature caches for M3T-Ensemble training and prediction."""
import hashlib
import json
from pathlib import Path



def ordered_smiles_hash(smiles):
 return hashlib.sha256(json.dumps([str(s) for s in smiles],ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()

def configure_cache(model, cache_dir, trust_legacy=False):
    from filelock import FileLock

    original = model.get_offline_features
    # Avoid nesting cache locks if the same Python process starts another run.
    original = getattr(original, '__dict__', {}).get('_m3t_original', original)
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    model.Config.DATA_DIR = str(cache_dir)

    def paths(split):
        path = cache_dir / f'{model.Config.CACHE_VERSION}_{split}.pt'
        return path, path.with_suffix('.pt.provenance.json')

    def provenance(smiles):
        return {'ordered_smiles_sha256': ordered_smiles_hash(smiles), 'rows': len(smiles),
                'chemberta_model': model.Config.CHEMBERTA_MODEL, 'cache_version': model.Config.CACHE_VERSION}

    def read_features(smiles, split, path, stamp, expected):
        cached = path.exists()
        if cached:
            if stamp.exists():
                if json.loads(stamp.read_text(encoding='utf-8')) != expected:
                    raise ValueError(f'Cache provenance mismatch: {path}')
            elif not trust_legacy:
                raise ValueError(f'Legacy cache has no ordered-SMILES provenance: {path}. Rebuild it in a new directory, '
                                 'or explicitly use --trust-legacy-cache after checking the original data/order.')
        arrays = original(smiles, split)
        if len(arrays) != 5:
            raise ValueError('Expected five cached arrays')
        for array, dim in zip(arrays, (384, 10, 167, 1024, 23)):
            if array.shape != (len(smiles), dim):
                raise ValueError(f'Wrong feature shape: {array.shape}')
            if not model.np.isfinite(array).all():
                raise ValueError('Non-finite cache features')
        if not cached or not stamp.exists():
            stamp.write_text(json.dumps(expected, ensure_ascii=False, indent=2), encoding='utf-8')
        return arrays


    def checked(smiles, split):
        path, stamp = paths(split)
        expected = provenance(smiles)
        # Each input has its own ordered list of molecules. Never join caches.
        with FileLock(str(path) + '.lock'):
            return read_features(smiles, split, path, stamp, expected)

    checked._m3t_original = original
    model.get_offline_features = checked


if __name__ == '__main__':
    raise SystemExit('Cache helper only. Train with the root run.py or model_640/03_main.py.')
