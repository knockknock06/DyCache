"""Check the packaged inputs and optionally download pinned base models."""
import argparse
import hashlib
import json
from pathlib import Path

from multimodel_registry import ASSETS, MODELS, hf_cache, model_config_hash, model_path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_weights(path):
    indexes = list(path.glob('*.safetensors.index.json')) or list(path.glob('pytorch_model*.bin.index.json'))
    if indexes:
        shards = set(json.loads(indexes[0].read_text())['weight_map'].values())
        missing = sorted(name for name in shards if not (path/name).is_file())
        if missing:
            raise FileNotFoundError(f'{path}: missing model shards {missing}')
    elif not ((path/'model.safetensors').is_file() or (path/'pytorch_model.bin').is_file()):
        raise FileNotFoundError(f'{path}: model weights not found')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', choices=MODELS)
    parser.add_argument('--download', action='store_true',
                        help='Fetch configured Hugging Face revisions if absent')
    parser.add_argument('--bundled-only', action='store_true',
                        help='Verify WikiText and CSKV payloads without model weights')
    args = parser.parse_args()
    if args.bundled_only and args.download:
        parser.error('--bundled-only and --download are mutually exclusive')

    from datasets import Dataset
    folder = ASSETS/'prompt'
    prompt = json.loads((folder/'source.json').read_text())
    text = '\n\n'.join(Dataset.from_file(str(folder/prompt['filename']))['text'])
    assert hashlib.sha256(text.encode()).hexdigest() == prompt['text_sha256']
    print('WikiText training prompt verified')
    for key in args.model or MODELS:
        spec = MODELS[key]
        if not args.bundled_only:
            path = model_path(key)
            try:
                model_config_hash(key)
                verify_weights(path)
            except FileNotFoundError:
                if not args.download or 'revision' not in spec:
                    raise
                from huggingface_hub import snapshot_download
                snapshot_download(
                    repo_id=spec['repo'], revision=spec['revision'], cache_dir=hf_cache(),
                    local_dir=None if path.is_relative_to(hf_cache().resolve()) else path,
                    allow_patterns=['*.json', '*.safetensors', '*.model', 'vocab.json', 'merges.txt', '*.tiktoken'],
                )
                model_config_hash(key)
                verify_weights(path)
            print(f'{key}: model config and shard inventory verified at {path}')
        for f in spec.get('factor_files',{}).values():
            path = ASSETS/'factors'/key/f['filename']
            assert sha(path) == f['sha256'], path
            print(f'{key}: {path.name} verified')


if __name__ == '__main__':
    main()
