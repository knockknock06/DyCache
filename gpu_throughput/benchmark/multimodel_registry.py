"""Model checkpoints and data locations for the Athena throughput benchmark."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent
ASSETS = PACKAGE/'assets'
RECORDED = PACKAGE/'recorded'
MODELS = json.loads((ASSETS/'models.json').read_text())
FIGURE18 = json.loads((ASSETS/'figure18.json').read_text())
METHODS = ['alisa', 'dense_fullkv', 'hcache', 'without_rp', 'sparse_fullkv', 'solidattention', 'ours']
FIGURE_METHODS = [method for method in METHODS if method != 'alisa']
FACTOR_NAME = 'density_k_0.5_v_0.5_quant_k_16_v_16_asvd_window_0__{}.ckpt'


def hf_cache():
    xdg = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home()/'.cache')))
    hub_home = Path(os.environ.get('HF_HOME', str(xdg/'huggingface')))
    return Path(os.environ.get('HF_HUB_CACHE', str(hub_home/'hub'))).expanduser()


def model_path(key):
    """Prefer an explicit model path or an organized directory of local snapshots."""
    spec = MODELS[key]
    override = os.environ.get(f'DYCACHE_MODEL_{key.upper()}')
    if override:
        return Path(override).expanduser().resolve()
    local_models = os.environ.get('DYCACHE_MODELS_DIR')
    if local_models:
        return (Path(local_models).expanduser()/key).resolve()
    if 'athena_path' in spec:
        return Path(spec['athena_path'])
    return (hf_cache()/('models--'+spec['repo'].replace('/', '--'))/
            'snapshots'/spec['revision'])


def model_config_hash(key):
    path = model_path(key)/'config.json'
    if not path.is_file():
        raise FileNotFoundError(f'{key}: {path} is missing. See README.md and assets/models.json.')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != MODELS[key]['config_sha256']:
        raise ValueError(f'{key}: config SHA-256 differs from the Fig. 18 checkpoint at {path}')
    return actual
