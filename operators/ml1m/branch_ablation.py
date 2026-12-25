"""Frozen message interventions; retains graph construction/CI and dormant parameters."""
import hashlib,json
import torch
CONFIG = {'version': 'graph-message-mechanism-v1', 'candidate_id': 'M_NOKG_K1_EDGE', 'intent_enabled': True, 'kg_enabled': False, 'seed': 2022, 'gate_retained': True, 'CI_and_clustering_retained': True, 'disable_scope': 'prediction graph message injection, not knowledge-free training', 'construction_parent': 'M_GATE_L3_SRCGATE'}
DIGEST=hashlib.sha256(json.dumps(CONFIG,sort_keys=True,separators=(',',':')).encode()).digest()
def init_identity(graph):
    graph.register_buffer('ablation_identity',torch.tensor(list(DIGEST),dtype=torch.uint8,device=graph.W_I.device))
def check_identity(state,prefix):
    actual=state.get(prefix+'ablation_identity')
    expected=torch.tensor(list(DIGEST),dtype=torch.uint8)
    if actual is None or not torch.equal(actual.detach().cpu(),expected):
        raise RuntimeError('Branch ablation immutable configuration mismatch')
def select_messages(di,dk):
    return (di if CONFIG['intent_enabled'] else torch.zeros_like(di),
            dk if CONFIG['kg_enabled'] else torch.zeros_like(dk))
