"""Elementwise sigmoid gating between the mother's attention context and W_o.

Adapted connection from https://github.com/qiuzh20/gated_attention (G1).
No second encoder, new contrastive objective, graph injection, or target input.
The existing shared encoder is gated on both base-routing and enhanced calls.
Only training-mode calls are counted; statistics include padding positions.
"""
import hashlib
import json
import math
import weakref

import torch
from torch import nn


CONFIG = {
    'variant': 'GATE',
    'version': 'dual-graph-fusion-v1',
    'fusion_mode': 'SRCGATE',
    'gate_parameter_count': 12288,
    'fusion_parameter_count': 24704,
    'hidden_size': 64,
    'encoder_layers': 3,
    'new_parameter_count': 36992,
    'new_trainable_parameters': 36992,
    'gate': 'sigmoid(input_tensor @ Wg.T)',
    'bias': False,
    'placement': 'after attention-probability dropout and weighted-value aggregation; before original dense W_o',
    'initialization_seed': 2022,
    'initialization': 'CPU local-generator Xavier uniform; preserve common RNG; not identity',
    'applies_to': 'all calls of the shared original sequence encoder, including eval/no_grad base routing',
    'original_V_mask_dropout_residual_LayerNorm_FFN_unchanged': True,
    'new_auxiliary_loss': False,
    'new_graph_input': False,
    'target_input': False,
    'new_encoder_calls': 0,
    'statistics_scope': 'training-mode per-layer calls; all physical token positions including padding; repeated calls are exposures, not unique histories',
}


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _tensor_sha(named):
    digest = hashlib.sha256()
    for name, value in sorted(named):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode() + b'\0')
        digest.update(str((tuple(value.shape), str(value.dtype))).encode() + b'\0')
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class GatedAttentionExtension(nn.Module):
    variant = 'GATE'

    def __init__(self, device=None, dtype=None):
        super().__init__()
        # Linear's default initialization and Xavier draws never advance mother RNG.
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device='cpu').manual_seed(CONFIG['initialization_seed'])
            self.gates = nn.ModuleList([
                nn.Linear(CONFIG['hidden_size'], CONFIG['hidden_size'], bias=False)
                for _ in range(CONFIG['encoder_layers'])
            ])
            for gate in self.gates:
                nn.init.xavier_uniform_(gate.weight, generator=generator)
        from graph_fusion import GraphFusion
        self.fusion = GraphFusion(CONFIG['fusion_mode'], CONFIG['encoder_layers'])
        self.config = dict(CONFIG)
        self.config_sha256 = _json_sha(self.config)
        self.register_buffer('configuration_identity', torch.tensor(list(bytes.fromhex(self.config_sha256)), dtype=torch.uint8))
        if sum(p.numel() for p in self.parameters()) != CONFIG['new_parameter_count']:
            raise RuntimeError('Fixed GATE parameter count differs')
        self.to(device=device, dtype=dtype)
        self.reset_epoch()
        # The hooks retain only a weak reference; no model/activation graph cache.
        reference = weakref.ref(self)
        for index, gate in enumerate(self.gates):
            def hook(gradient, idx=index, ref=reference):
                module = ref()
                if module is not None and module.training:
                    with torch.no_grad():
                        norm2 = gradient.detach().float().square().sum(dtype=torch.float64)
                        row = module._stats['layers'][idx]
                        row['gradient_squared_norm_sum'] = norm2 if row['gradient_squared_norm_sum'] is None else row['gradient_squared_norm_sum'] + norm2
                        row['gradient_calls'] += 1
                return gradient
            gate.weight.register_hook(hook)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        identity = state.get(prefix + 'configuration_identity')
        expected = self.configuration_identity
        if (identity is None or identity.dtype != expected.dtype or identity.shape != expected.shape
                or not torch.equal(identity.detach().cpu(), expected.detach().cpu())):
            raise RuntimeError('GATE immutable configuration identity mismatch')
        for name, parameter in self.named_parameters():
            value = state.get(prefix + name)
            if value is None or value.shape != parameter.shape or not value.is_floating_point() or not bool(torch.isfinite(value).all()):
                raise RuntimeError('GATE missing or invalid parameter: ' + name)
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def forward(self, index, input_tensor, context):
        if index not in range(CONFIG['encoder_layers']):
            raise ValueError('GATE layer index outside frozen encoder')
        if input_tensor.ndim != 3 or input_tensor.shape != context.shape or context.shape[-1] != CONFIG['hidden_size']:
            raise ValueError('GATE requires matching [batch, physical positions, 64] tensors')
        if input_tensor.device != context.device or input_tensor.dtype != context.dtype:
            raise ValueError('Gate query and context must share dtype/device')
        gate = torch.sigmoid(self.gates[index](input_tensor))
        result = context * gate
        if self.training:
            self._record(index, gate, context, result)
        return result

    @torch.no_grad()
    def _record(self, index, gate, before, after):
        value = gate.detach().float()
        row = self._stats['layers'][index]
        values = torch.stack((
            value.sum(dtype=torch.float64), value.square().sum(dtype=torch.float64),
            (value < .05).sum().double(), (value > .95).sum().double(),
            before.detach().float().square().sum(dtype=torch.float64),
            after.detach().float().square().sum(dtype=torch.float64),
        ))
        row['sum'] = values if row['sum'] is None else row['sum'] + values
        bounds = torch.stack((value.min(), value.max()))
        if row['bounds'] is None:
            row['bounds'] = bounds
        else:
            row['bounds'] = torch.stack((torch.minimum(row['bounds'][0], bounds[0]), torch.maximum(row['bounds'][1], bounds[1])))
        row['calls'] += 1
        row['history_exposures'] += int(gate.shape[0])
        row['physical_token_exposures'] += int(gate.shape[0] * gate.shape[1])
        row['feature_exposures'] += gate.numel()

    def reset_epoch(self, epoch=None):
        self.fusion.reset_epoch(epoch)
        self._stats = {'epoch': epoch, 'layers': [
            {'calls': 0, 'history_exposures': 0, 'physical_token_exposures': 0,
             'feature_exposures': 0, 'sum': None, 'bounds': None,
             'gradient_calls': 0, 'gradient_squared_norm_sum': None}
            for _ in range(CONFIG['encoder_layers'])
        ]}

    def audit_state(self):
        return {
            'config': dict(self.config),
            'config_sha256': self.config_sha256,
            'parameter_count': sum(p.numel() for p in self.parameters()),
            'trainable_parameter_count': sum(p.numel() for p in self.parameters() if p.requires_grad),
            'parameter_tensor_sha256': _tensor_sha(self.named_parameters()),
            'buffer_tensor_sha256': _tensor_sha(self.named_buffers()),
            'state_tensor_sha256': _tensor_sha(self.state_dict().items()),
        }

    def state_summary(self):
        return self.audit_state()

    def stats_snapshot(self):
        result = {'variant': 'GATE', 'epoch': self._stats['epoch'],
                  'scope': CONFIG['statistics_scope'], 'includes_padding': True,
                  'state': self.audit_state(), 'layers': []}
        for index, row in enumerate(self._stats['layers']):
            output = {key: row[key] for key in ('calls', 'history_exposures', 'physical_token_exposures', 'feature_exposures', 'gradient_calls')}
            output['layer'] = index
            output['gradient_squared_norm_sum'] = (None if row['gradient_squared_norm_sum'] is None
                                                     else float(row['gradient_squared_norm_sum'].detach().cpu()))
            if row['sum'] is not None:
                total, squared, low, high, before2, after2 = row['sum'].detach().cpu().tolist()
                n = row['feature_exposures']
                mean = total / n
                output.update(gate_mean=mean, gate_std=math.sqrt(max(0., squared/n-mean*mean)),
                              gate_below_005_fraction=low/n, gate_above_095_fraction=high/n,
                              gate_min=float(row['bounds'][0].detach().cpu()),
                              gate_max=float(row['bounds'][1].detach().cpu()),
                              context_before_squared_norm=before2, context_after_squared_norm=after2,
                              after_to_before_l2=math.sqrt(after2/before2) if before2 else None)
            result['layers'].append(output)
        result['fusion'] = self.fusion.stats_snapshot()
        result['forward_layer_calls'] = sum(row['calls'] for row in self._stats['layers'])
        return result


class _GateCall:
    """Non-module callback: gate weights are registered only in seq.extension."""
    def __init__(self, extension, index):
        self.reference = weakref.ref(extension)
        self.index = index

    def __call__(self, query, context):
        extension = self.reference()
        if extension is None:
            raise RuntimeError('GATE extension was destroyed')
        return extension(self.index, query, context)


def install(seq_model, graph_asset_path=None):
    if graph_asset_path is not None:
        raise ValueError('GATE consumes no additional graph asset')
    if not hasattr(seq_model, 'dual_graph'):
        raise ValueError('Attach the unchanged effective mother graph before GATE')
    if hasattr(seq_model, 'extension'):
        raise ValueError('Extension already installed')
    if any(hasattr(seq_model, key) for key in ('abc_module', 'joint_history_alignment')):
        raise ValueError('GATE must not stack a previous experimental module')
    graph = seq_model.dual_graph
    if any(hasattr(graph, key) for key in ('frequency_fusion', 'relation_attention', 'global_scalar_gate', 'adaptive_gate')):
        raise ValueError('GATE requires the effective mother graph, not a newer experiment')
    layers = list(seq_model.item_encoder.layer)
    if len(layers) != CONFIG['encoder_layers']:
        raise ValueError('GATE requires the frozen two-layer encoder')
    for layer in layers:
        attention = layer.attention
        if attention.all_head_size != CONFIG['hidden_size'] or attention.query.in_features != CONFIG['hidden_size']:
            raise ValueError('GATE requires hidden_size64')
        if hasattr(attention, '_extension_gate'):
            raise ValueError('Attention gate already attached')
        if '_extension_gate' not in attention.forward.__code__.co_names:
            raise ValueError('modules.py does not contain the frozen pre-Wo gate hook')
    reference = layers[0].attention.query.weight
    extension = GatedAttentionExtension(device=reference.device, dtype=reference.dtype)
    extension.train(seq_model.training)
    seq_model.extension = extension
    for index, layer in enumerate(layers):
        object.__setattr__(layer.attention, '_extension_gate', _GateCall(extension, index))
        from graph_fusion import QKCall
        object.__setattr__(layer.attention, '_extension_qk', QKCall(extension, index))
    return extension
