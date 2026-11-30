"""Offline real Quanto qint8 study on one layer of a tiny local PyTorch model.

Optional dependencies are pinned in examples/requirements-quanto.txt. Nothing is
downloaded, trained or evaluated on a task. The report contains no raw tensors.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version as distribution_version
import json
import os
from pathlib import Path
import platform

import numpy as np

from roundofflab import __version__, render_report, study
from roundofflab.analysis import fingerprint
from roundofflab.io import npy_bytes, write_artifacts

MODEL_SEED = 1729
INPUT_SEED = 2718
LAYER_NAME = 'projection'
CANDIDATE_NAME = 'optimum-quanto-qint8'
QUANTO_VERSION = '0.2.7'


def _initialize_linear(layer, generator):
    import torch
    with torch.no_grad():
        layer.weight.copy_(torch.empty_like(layer.weight).uniform_(-0.4, 0.4, generator=generator))
        layer.bias.copy_(torch.empty_like(layer.bias).uniform_(-0.1, 0.1, generator=generator))


def _tensor_hash(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    digest = sha256()
    digest.update(str(array.dtype).encode('ascii'))
    digest.update(str(array.shape).encode('ascii'))
    digest.update(array.tobytes(order='C'))
    return digest.hexdigest()


def _state_hash(model, names=None):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        if names is not None and name not in names:
            continue
        digest.update(name.encode('utf-8'))
        digest.update(_tensor_hash(tensor).encode('ascii'))
    return digest.hexdigest()


def _cohort_metadata(inputs, indices, *, role, calibration):
    return {
        'role': role,
        'shape': list(inputs.shape),
        'dtype': str(inputs.dtype),
        'sha256': fingerprint(inputs),
        'batch_size': 4,
        'batch_count': len(inputs) // 4,
        'source_sample_indices': indices,
        'used_for_quantizer_calibration': calibration,
    }


def build_payloads(*, bootstrap_samples=1000):
    # Imports stay inside the optional example so ordinary RoundoffLab use never
    # imports torch or Quanto. Offline flags also prevent accidental Hub access.
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    from torch import nn
    import optimum.quanto as quanto
    from optimum.quanto import Calibration, freeze, qint8, quantize
    from optimum.quanto.nn import QModuleMixin

    installed_quanto = distribution_version('optimum-quanto')
    if installed_quanto != QUANTO_VERSION or quanto.__version__ != QUANTO_VERSION:
        raise RuntimeError(f'this study requires optimum-quanto=={QUANTO_VERSION}; found {installed_quanto}')
    torch.manual_seed(MODEL_SEED)
    model_generator = torch.Generator(device='cpu').manual_seed(MODEL_SEED)
    class TinyLinearModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Linear(8, 8)
            self.activation = nn.GELU()
            self.projection = nn.Linear(8, 4)

        def forward(self, inputs):
            return self.projection(self.activation(self.stem(inputs)))

    model = TinyLinearModel().eval()
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            _initialize_linear(layer, model_generator)
    selected_layer = getattr(model, LAYER_NAME)
    original_type = f'{type(selected_layer).__module__}.{type(selected_layer).__qualname__}'
    reference = selected_layer.weight.detach().cpu().numpy().copy()
    reference_state_hash = _state_hash(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    unselected_names = {name for name in model.state_dict() if not name.startswith(LAYER_NAME + '.')}
    unselected_before = _state_hash(model, unselected_names)

    input_generator = torch.Generator(device='cpu').manual_seed(INPUT_SEED)
    all_inputs = torch.randn(16, 8, generator=input_generator, dtype=torch.float32)
    calibration_batches = list(all_inputs[:8].split(4))
    discovery = all_inputs[:8].numpy().copy()
    validation = all_inputs[8:].numpy().copy()

    quantize(model, weights=qint8, activations=None, include=[LAYER_NAME])
    with torch.inference_mode(), Calibration():
        for batch in calibration_batches:
            model(batch)
    freeze(model)
    candidate = getattr(model, LAYER_NAME).weight.dequantize().detach().cpu().numpy().copy()
    quantized_linear_count = sum(isinstance(module, QModuleMixin) for module in model.modules())
    if quantized_linear_count != 1:
        raise RuntimeError(f'expected exactly one quantized Linear; found {quantized_linear_count}')
    if _state_hash(model, unselected_names) != unselected_before:
        raise RuntimeError('an unselected model tensor changed during weight-only quantization')
    if reference.shape != (4, 8) or candidate.shape != reference.shape:
        raise RuntimeError('selected Linear export shape changed')
    if np.array_equal(reference, candidate):
        raise RuntimeError('Quanto export unexpectedly equals the float32 reference exactly')

    metadata = {
        'study_kind': 'third_party_weight_only_quantizer',
        'scope': 'single bias-free Linear contribution; no pretrained model, training, dataset or task evaluation',
        'model': {
            'kind': 'local_tiny_pytorch_feedforward',
            'seed': MODEL_SEED,
            'architecture': ['nn.Linear(8, 8)', 'nn.GELU()', LAYER_NAME + ': nn.Linear(8, 4)'],
            'state_sha256_before_quantization': reference_state_hash,
            'parameter_count': parameter_count,
        },
        'layer': {
            'name': LAYER_NAME,
            'type': original_type,
            'shape': list(reference.shape),
            'bias_included_in_study': False,
            'quantized_linear_count': quantized_linear_count,
        },
        'quantizer': {
            'name': 'optimum-quanto',
            'version': installed_quanto,
            'weight_type': 'qint8',
            'activation_type': None,
            'include': [LAYER_NAME],
            'dequantized_export': CANDIDATE_NAME + '.npy',
            'calibration_note': 'Discovery forwards run under Quanto Calibration; qint8 weight-only scales are weight-derived and no activation quantizer is enabled.',
        },
        'versions': {
            'roundofflab': __version__,
            'torch': torch.__version__,
            'numpy': np.__version__,
            'python': platform.python_version(),
            'device': 'cpu',
        },
        'hashes': {
            'reference_sha256': fingerprint(reference),
            'candidate_sha256': fingerprint(candidate),
        },
        'cohorts': {
            'discovery': _cohort_metadata(discovery, list(range(8)), role='calibration', calibration=True),
            'validation': _cohort_metadata(validation, list(range(8, 16)), role='holdout', calibration=False),
        },
        'cohort_design': {
            'input_seed': INPUT_SEED,
            'disjoint_source_indices': True,
            'exact_numeric_overlap_checked_by_study': True,
            'independence_verified': False,
        },
        'offline': {'network_used': False, 'downloads': False},
    }

    result = study(reference, discovery, validation, candidates={CANDIDATE_NAME: candidate},
                   title='Quanto qint8: one local Linear, discovery versus holdout',
                   bootstrap_samples=bootstrap_samples, provenance=metadata)
    for name, view in result['cohorts'].items():
        view['sample_label'] = f'local generated {name}; {LAYER_NAME}; no task labels'
    result['warnings'][:0] = [
        'Tiny randomly initialized local model: not a pretrained-model or task-accuracy benchmark.',
        'Only the selected Linear weights are quantized; its bias and the rest of the model are outside this matrix study.',
        'Disjoint generated indices and zero exact row overlap do not prove independence for real-world data.',
    ]
    json_payload = (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    payloads = {
        'reference.npy': npy_bytes(reference),
        CANDIDATE_NAME + '.npy': npy_bytes(candidate),
        'candidates.json': json.dumps({CANDIDATE_NAME: CANDIDATE_NAME + '.npy'}, indent=2).encode('utf-8'),
        'study.json': (json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'),
        'report.json': json_payload,
        'index.html': render_report(result).encode('utf-8'),
    }
    return payloads, result, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    args = parser.parse_args()
    payloads, result, metadata = build_payloads(bootstrap_samples=args.bootstrap_samples)
    write_artifacts(args.out, payloads, force=args.force)
    print(json.dumps({'quantizer': metadata['quantizer'], 'versions': metadata['versions'],
                      'selection': result['selection']}, allow_nan=False))
    print(f"Report: {args.out / 'index.html'}")


if __name__ == '__main__':
    main()
