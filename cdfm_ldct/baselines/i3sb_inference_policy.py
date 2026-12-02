"""Keep the 25-step protocol separate from other prediction runs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path

DEFAULT_NFE = 25


def require_nfe25(nfe):
    if int(nfe) != DEFAULT_NFE:
        raise ValueError("The paper comparison uses 25 inference steps. Use --nfe 25.")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def claim_output_contract(args):
    require_nfe25(args.nfe)
    directory = Path(args.output_dir)
    if directory.is_symlink():
        raise ValueError('Prediction output must not be a symlink')
    contract = dict(schema='i3sb-nfe25-output-v1', nfe=25,
        index_sha256=_sha(args.index), checkpoint_sha256=_sha(args.checkpoint),
        eta=float(args.eta), seed=int(args.seed), amp=bool(args.amp),
        clip_denoise=bool(args.clip_denoise), keyed_sampling=bool(args.keyed_sampling),
        batch_size=int(args.batch_size), num_shards=int(args.num_shards),
        ema='materialized_once', source_intensity='unchanged_index')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'inference_contract.json'
    with (directory / '.inference_contract.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text()) != contract:
                raise ValueError('Existing I3SB prediction contract differs; refusing mixed results')
        else:
            if any(p.suffix == '.npy' for p in directory.iterdir()):
                raise ValueError('Unlabelled existing predictions cannot be reused as NFE25')
            temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(contract, sort_keys=True, indent=2) + '\n')
            os.replace(temp, path)
    return contract
