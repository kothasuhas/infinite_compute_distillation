"""Freeze an untrained model using the original d8 standard initialization recipe."""
import json
from pathlib import Path
import tempfile

from experiments.true_target.spec import BOS, CONTEXT, EOS, ROOT, TARGET_SEED, digest, write_json


def verify_target(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest.get('target_kind') != 'random' or manifest.get('training_updates') != 0:
        raise ValueError('Expected a frozen random target with zero training updates')
    for name, checksum in manifest['sha256'].items():
        if digest(path / name) != checksum:
            raise ValueError(f'Random target changed: {name}')
    return manifest


def freeze_random_target(path, seed=TARGET_SEED, config=None):
    import torch
    from configs import all_configs
    from distribution import LMDistribution
    from experiments.true_target.initialization import state_digest
    from experiments.true_target.native import load_decoder

    path = Path(path)
    if path.exists():
        manifest = verify_target(path)
        if manifest['model_seed'] != seed:
            raise ValueError('Existing random-target seed differs from the requested seed')
        return manifest
    path.parent.mkdir(parents=True, exist_ok=True)
    original_config = all_configs['d8']
    architecture = config or json.loads((ROOT / 'assets/d8_config.json').read_text())
    try:
        all_configs['d8'] = type(original_config).from_dict(architecture)
        all_configs['d8'].bos_token_id, all_configs['d8'].eos_token_id = BOS, EOS
        distribution = LMDistribution('d8', qk_norm=False)
        distribution.distribution_init(device='cpu', seed=seed, precision='mp', init_style='std')
        distribution.model.requires_grad_(False).eval()
        initial_state = state_digest(distribution)
        with tempfile.TemporaryDirectory(prefix='freeze-random-', dir=path.parent) as directory:
            stage = Path(directory)
            distribution.save(stage)
            native = load_decoder(stage, device='cpu')
            generator = torch.Generator().manual_seed(1791)
            ids = torch.randint(0, native.config['vocab_size'], (2, CONTEXT), generator=generator)
            ids[:, 0] = BOS
            with torch.inference_mode():
                expected = distribution.model(ids, use_cache=False).logits
                actual, _ = native(ids)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
            manifest = dict(version='random_target_ctx16_v1', target_kind='random', model_seed=seed,
                training_updates=0, training_predicted_tokens=0, context_length=CONTEXT,
                architecture=json.loads((stage / 'config.json').read_text()),
                dtype='fp32 weights; bf16 autocast matmuls',
                initialization=dict(recipe='original d8 std initialization, no optimizer steps',
                    state_sha256=initial_state, tensors=len(distribution.model.state_dict()),
                    parameters=sum(p.numel() for p in distribution.model.parameters()),
                    cpu_capability=torch.backends.cpu.get_cpu_capability(), torch_version=torch.__version__,
                    distribution_source_sha256=digest(ROOT / 'distribution.py')),
                verification=dict(native_hf_fp32_max_difference=float((actual-expected).abs().max()),
                                  contexts=2, finite_logits=bool(torch.isfinite(actual).all())),
                sha256={name: digest(stage / name) for name in ('config.json', 'model.safetensors')})
            if not manifest['verification']['finite_logits']:
                raise RuntimeError('Random target has nonfinite logits')
            write_json(stage / 'manifest.json', manifest)
            stage.rename(path)
        for file in path.iterdir():
            file.chmod(0o444)
        path.chmod(0o555)
        return verify_target(path)
    finally:
        all_configs['d8'] = original_config
