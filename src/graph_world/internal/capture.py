"""Core K4 residual capture at the second update and final generation-prefix token."""
from collections import defaultdict
import json
from ..graphs import derive_legal_answer_candidates
from ..models import HFMultimodalModel
from ..prompts import request_from_record

ROLES = ('second_update_span', 'answer_readout')
DEPTH = 0.8


def prepare(model, request):
    model.load()
    processor = model._processor
    messages = model.build_messages(request)
    kwargs = dict(model.spec.chat_template_kwargs)
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              continue_final_message=False, **kwargs)
    raw = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                       continue_final_message=False, return_dict=True, return_tensors='pt', **kwargs)
    prefix = tuple(raw['input_ids'].detach().cpu().tolist()[0])
    encoded = processor.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    rendered_ids = tuple(encoded['input_ids'])
    offsets = encoded['offset_mapping']
    spans = defaultdict(list)
    for part in request.ordered_content:
        if part.kind != 'text':
            continue
        char_start = rendered.index(part.value)
        assert rendered.count(part.value) == 1
        char_end = char_start + len(part.value)
        indices = [i for i, (start, end) in enumerate(offsets)
                   if end > start and start >= char_start and end <= char_end]
        role_ids = rendered_ids[indices[0]:indices[-1] + 1]
        matches = [start for start in range(len(prefix) - len(role_ids) + 1)
                   if prefix[start:start + len(role_ids)] == role_ids]
        assert len(matches) == 1
        start = matches[0]
        spans[part.role].append((start, start + len(role_ids)))
    start, end = spans['edit_2'][0]
    positions = {'second_update_span': tuple(range(start, end)), 'answer_readout': (len(prefix) - 1,)}
    return {'inputs': raw.to(model._resolved_device), 'rendered_prompt': rendered,
            'spans': dict(spans), 'positions': positions}


def site(model, depth=DEPTH):
    layers = model._model.model.language_model.layers
    index = min(range(len(layers)), key=lambda i: (abs((1.0 if len(layers) == 1 else i / (len(layers) - 1)) - depth), i))
    return index, layers[index]


def capture(model, request, candidates):
    prepared = prepare(model, request)
    layer_index, layer = site(model)
    activations = {role: [] for role in ROLES}

    def hook(module, inputs, output):
        for role, positions in prepared['positions'].items():
            value = output[:, list(positions), :]
            activations[role].append(value.detach().clone().cpu())
        return output

    handle = layer.register_forward_hook(hook)
    try:
        scores = model.score_candidates(request, candidates)
    finally:
        handle.remove()
    assert all(len(values) == len(candidates) for values in activations.values())
    return prepared, layer_index, activations, scores


def score_summary(derived, result):
    scores = {s.candidate.candidate_id: float(s.sum_log_probability) for s in result.scores}
    correct = scores[derived.correct_candidate_id]
    wrong = [v for k, v in scores.items() if k != derived.correct_candidate_id]
    return {'candidate_sum_log_probabilities': scores, 'correct_candidate_id': derived.correct_candidate_id,
            'initial_candidate_id': derived.initial_candidate_id, 'final_candidate_id': derived.final_candidate_id,
            'correct_margin': correct - max(wrong),
            'initial_minus_final': scores[derived.initial_candidate_id] - scores[derived.final_candidate_id]}


def capture_manifest(manifest, model_id, family, output_dir):
    from safetensors.torch import save_file
    from .intervention import centered_log_probabilities
    model = HFMultimodalModel(model_id, family=family)
    protocol = {'protocol_id': 'likelihood_margin_stage3b_v1', 'schema_version': '1.0'}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'captures.jsonl').open('w') as stream:
        for i, line in enumerate(manifest.read_text().splitlines()):
            row = json.loads(line)
            derived = derive_legal_answer_candidates(row, protocol)
            prepared, index, activations, result = capture(model, request_from_record(row, manifest.parent), derived.candidates)
            filename = f'{i:05d}.safetensors'
            save_file({role: values[0].contiguous() for role, values in activations.items()}, str(output_dir / filename))
            summary = score_summary(derived, result)
            record = {'record': row, 'manifest_dir': str(manifest.parent.resolve()), 'tensor_file': filename, 'layer_index': index,
                      'positions': prepared['positions'], 'spans': prepared['spans'], 'scores': summary,
                      'model_id': model_id, 'model_family': family,
                      'centered_candidate_sum_log_probabilities': centered_log_probabilities(summary['candidate_sum_log_probabilities'])}
            stream.write(json.dumps(record, sort_keys=True) + '\n')
    return output_dir / 'captures.jsonl'
