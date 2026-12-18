from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping
from .graphs import AnswerCandidate, LegalAnswerCandidates, derive_legal_answer_candidates
from .prompts import ModelRequest, request_from_record

PRODUCTION_SCHEMA_VERSION = '2.0'
PRODUCTION_METHOD = 'teacher_forced_terminated_legal_support'
ASSISTANT_END_OF_TURN = {'qwen3_5': '<|im_end|>', 'qwen3_vl': '<|im_end|>', 'gemma4': '<turn|>'}

@dataclass(frozen=True)
class AssistantTerminator:
    semantic: str
    text: str
    token_ids: tuple[int, ...]

@dataclass(frozen=True)
class CandidateSequenceScore:
    candidate: AnswerCandidate
    token_ids: tuple[int, ...]
    token_log_probabilities: tuple[float, ...]
    sum_log_probability: float
    mean_log_probability: float
    answer_token_count: int
    terminator_token_count: int

    @property
    def answer_token_ids(self):
        return self.token_ids[:self.answer_token_count]

    @property
    def terminator_token_ids(self):
        return self.token_ids[self.answer_token_count:]

    @property
    def answer_token_log_probabilities(self):
        return self.token_log_probabilities[:self.answer_token_count]

    @property
    def terminator_token_log_probabilities(self):
        return self.token_log_probabilities[self.answer_token_count:]

@dataclass(frozen=True)
class CandidateScoringResult:
    model_id: str
    prefix_token_count: int
    scores: tuple[CandidateSequenceScore, ...]
    terminator: AssistantTerminator

@dataclass(frozen=True)
class _GemmaAppendPrefix:
    tokenizer: Any
    text_token_ids: tuple[int, ...]


def score_candidates(
    self,
    request: ModelRequest,
    candidates: tuple[AnswerCandidate, ...],
) -> CandidateScoringResult:
    """Score each terminated candidate under the same multimodal prefix."""

    self.load()

    messages = self.build_messages(request)
    prefix_text = _render_template(
        self._processor,
        messages,
        add_generation_prompt=True,
        continue_final_message=False,
        template_kwargs=self.spec.chat_template_kwargs,
    )
    prefix_inputs = _tokenize_template(
        self._processor,
        messages,
        add_generation_prompt=True,
        continue_final_message=False,
        template_kwargs=self.spec.chat_template_kwargs,
    )
    prefix_ids = _single_tensor_row(prefix_inputs['input_ids'])
    gemma_prefix = (
        _prepare_gemma_append_prefix(
            processor=self._processor,
            messages=messages,
            prefix_text=prefix_text,
            prefix_inputs=prefix_inputs,
            prefix_ids=prefix_ids,
            template_kwargs=self.spec.chat_template_kwargs,
        )
        if self.spec.family == "gemma4"
        else None
    )
    terminator = _resolve_assistant_terminator(self._processor, self.spec.family)

    scores: list[CandidateSequenceScore] = []
    for candidate in candidates:
        if gemma_prefix is not None:
            candidate_inputs, full_ids, candidate_ids = (
                _append_gemma_candidate(
                    processor=self._processor,
                    prefix=gemma_prefix,
                    prefix_text=prefix_text,
                    prefix_inputs=prefix_inputs,
                    prefix_ids=prefix_ids,
                    candidate=candidate,
                    torch=self._torch,
                )
            )
        else:
            candidate_messages = [
                *messages,
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": candidate.text}],
                },
            ]
            full_text = _render_template(
                self._processor,
                candidate_messages,
                add_generation_prompt=False,
                continue_final_message=True,
                template_kwargs=self.spec.chat_template_kwargs,
            )

            candidate_inputs = _tokenize_template(
                self._processor,
                candidate_messages,
                add_generation_prompt=False,
                continue_final_message=True,
                template_kwargs=self.spec.chat_template_kwargs,
            )
            full_ids = _single_tensor_row(candidate_inputs['input_ids'])
            candidate_ids = full_ids[len(prefix_ids) :]
            decoded_candidate = _decode_exact_candidate(
                self._processor, candidate_ids
            )
            assert (full_text == prefix_text + candidate.text
                    and full_ids[:len(prefix_ids)] == prefix_ids
                    and decoded_candidate == candidate.text)

        answer_token_count = len(candidate_ids)
        _verify_terminated_text_boundary(
            processor=self._processor,
            prefix_text=prefix_text,
            candidate=candidate,
            candidate_ids=candidate_ids,
            terminator=terminator,
        )
        candidate_inputs = _append_language_tokens(
            inputs=candidate_inputs,
            token_ids=terminator.token_ids,
            token_type_field=self.spec.sequence_token_type_field,
            torch=self._torch,
        )
        full_ids = full_ids + terminator.token_ids
        model_inputs = _move_inputs(candidate_inputs, self._resolved_device)

        with self._torch.inference_mode():
            outputs = self._model(
                **model_inputs,
                use_cache=False,
                return_dict=True,
            )
        token_log_probabilities = _candidate_token_log_probabilities(
            outputs=outputs,
            full_ids=full_ids,
            prefix_length=len(prefix_ids),
            torch=self._torch,
        )
        total = sum(token_log_probabilities)
        sequence_ids = full_ids[len(prefix_ids) :]
        scores.append(
            CandidateSequenceScore(
                candidate=candidate,
                token_ids=sequence_ids,
                token_log_probabilities=token_log_probabilities,
                sum_log_probability=total,
                mean_log_probability=total / len(token_log_probabilities),
                answer_token_count=answer_token_count,
                terminator_token_count=1,
            )
        )

    return CandidateScoringResult(
        model_id=self.model_id,
        prefix_token_count=len(prefix_ids),
        scores=tuple(scores),
        terminator=terminator,
    )

def _resolve_assistant_terminator(processor, family):
    text = ASSISTANT_END_OF_TURN[family]
    encoded = _tokenizer_encode(processor.tokenizer, text)
    assert len(encoded) == 1 and _tokenizer_decode(processor.tokenizer, encoded) == text
    return AssistantTerminator('assistant_end_of_turn', text, encoded)

def _verify_terminated_text_boundary(
    *,
    processor: Any,
    prefix_text: str,
    candidate: AnswerCandidate,
    candidate_ids: tuple[int, ...],
    terminator: AssistantTerminator,
) -> None:
    tokenizer = processor.tokenizer
    text_prefix_ids = _tokenizer_encode(
        tokenizer, prefix_text
    )
    combined_ids = _tokenizer_encode(
        tokenizer,
        prefix_text + candidate.text + terminator.text,
    )
    expected = text_prefix_ids + candidate_ids + terminator.token_ids
    assert combined_ids == expected

def _append_language_tokens(
    *,
    inputs: Mapping[str, Any],
    token_ids: tuple[int, ...],
    token_type_field: str | None,
    torch: Any,
) -> dict[str, Any]:
    """Append proven language tokens to all known sequence-aligned inputs."""

    extended = dict(inputs)
    extended["input_ids"] = torch.cat(
        (
            inputs["input_ids"],
            inputs["input_ids"].new_tensor([list(token_ids)]),
        ),
        dim=-1,
    )
    extended["attention_mask"] = torch.cat(
        (
            inputs["attention_mask"],
            inputs["attention_mask"].new_ones((1, len(token_ids))),
        ),
        dim=-1,
    )
    if token_type_field is not None:
        extended[token_type_field] = torch.cat(
            (
                inputs[token_type_field],
                inputs[token_type_field].new_zeros((1, len(token_ids))),
            ),
            dim=-1,
        )
    return extended

def _prepare_gemma_append_prefix(
    *,
    processor: Any,
    messages: list[dict[str, Any]],
    prefix_text: str,
    prefix_inputs: Any,
    prefix_ids: tuple[int, ...],
    template_kwargs: Mapping[str, Any],
) -> _GemmaAppendPrefix:
    tokenizer = processor.tokenizer
    without_generation = _render_template(
        processor,
        messages,
        add_generation_prompt=False,
        continue_final_message=False,
        template_kwargs=template_kwargs,
    )
    without_generation_ids = _tokenizer_encode(
        tokenizer, without_generation
    )
    text_token_ids = _tokenizer_encode(
        tokenizer, prefix_text
    )
    generation_suffix_ids = text_token_ids[len(without_generation_ids) :]

    attention = _single_tensor_row(
        prefix_inputs["attention_mask"]
    )
    token_types = _single_tensor_row(
        prefix_inputs["mm_token_type_ids"],
    )
    suffix_length = len(generation_suffix_ids)
    assert (prefix_text.startswith(without_generation)
            and text_token_ids[:len(without_generation_ids)] == without_generation_ids
            and generation_suffix_ids and prefix_ids[-suffix_length:] == generation_suffix_ids
            and all(value == 1 for value in attention[-suffix_length:])
            and all(value == 0 for value in token_types[-suffix_length:]))
    return _GemmaAppendPrefix(
        tokenizer=tokenizer,
        text_token_ids=text_token_ids,
    )

def _append_gemma_candidate(
    *,
    processor: Any,
    prefix: _GemmaAppendPrefix,
    prefix_text: str,
    prefix_inputs: Any,
    prefix_ids: tuple[int, ...],
    candidate: AnswerCandidate,
    torch: Any,
) -> tuple[dict[str, Any], tuple[int, ...], tuple[int, ...]]:
    candidate_ids = _tokenizer_encode(
        prefix.tokenizer,
        candidate.text,
    )
    combined_ids = _tokenizer_encode(
        prefix.tokenizer,
        prefix_text + candidate.text,
    )
    decoded = _tokenizer_decode(prefix.tokenizer, candidate_ids)
    processor_decoded = _decode_exact_candidate(processor, candidate_ids)

    assert (combined_ids == prefix.text_token_ids + candidate_ids
            and decoded == processor_decoded == candidate.text)
    input_ids = prefix_inputs["input_ids"]
    attention_mask = prefix_inputs["attention_mask"]
    token_types = prefix_inputs["mm_token_type_ids"]
    extended = dict(prefix_inputs)
    extended["input_ids"] = torch.cat(
        (
            input_ids,
            input_ids.new_tensor([list(candidate_ids)]),
        ),
        dim=-1,
    )
    extended["attention_mask"] = torch.cat(
        (
            attention_mask,
            attention_mask.new_ones((1, len(candidate_ids))),
        ),
        dim=-1,
    )
    extended["mm_token_type_ids"] = torch.cat(
        (
            token_types,
            token_types.new_zeros((1, len(candidate_ids))),
        ),
        dim=-1,
    )
    full_ids = prefix_ids + candidate_ids
    return extended, full_ids, candidate_ids

def _tokenizer_encode(tokenizer: Any, text: str) -> tuple[int, ...]:
    values = tokenizer.encode(text, add_special_tokens=False)
    return tuple(values)

def _tokenizer_decode(tokenizer: Any, token_ids: tuple[int, ...]) -> str:
    value = tokenizer.decode(
        list(token_ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return value

def _single_tensor_row(value: Any) -> tuple[int, ...]:
    rows = value.detach().cpu().tolist()
    return tuple(rows[0])

def _move_inputs(inputs: Mapping[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

def _render_template(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    continue_final_message: bool,
    template_kwargs: Mapping[str, Any],
) -> str:
    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
        **dict(template_kwargs),
    )
    return rendered

def _tokenize_template(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    continue_final_message: bool,
    template_kwargs: Mapping[str, Any],
) -> Any:
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
        return_dict=True,
        return_tensors="pt",
        **dict(template_kwargs),
    )

def _decode_exact_candidate(processor: Any, token_ids: tuple[int, ...]) -> str:
    decoded = processor.batch_decode(
        [list(token_ids)],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return decoded[0]

def _candidate_token_log_probabilities(
    *,
    outputs: Any,
    full_ids: tuple[int, ...],
    prefix_length: int,
    torch: Any,
) -> tuple[float, ...]:
    logits = outputs.logits

    values: list[float] = []
    for position in range(prefix_length, len(full_ids)):
        token_id = full_ids[position]
        row_logits = logits[0, position - 1, :]
        row_log_probabilities = torch.log_softmax(
            row_logits.float(), dim=-1
        )
        scalar = float(
            row_log_probabilities[token_id].detach().float().cpu().item()
        )
        values.append(scalar)
    return tuple(values)

def _production_scoring_payload(
    derived: LegalAnswerCandidates,
    result: CandidateScoringResult,
) -> dict[str, Any]:
    terminator = result.terminator

    score_by_id = {
        score.candidate.candidate_id: score for score in result.scores
    }
    correct = score_by_id[derived.correct_candidate_id]
    incorrect = [
        score
        for candidate_id, score in score_by_id.items()
        if candidate_id != derived.correct_candidate_id
    ]
    argmax = max(
        result.scores,
        key=lambda score: score.sum_log_probability,
    )
    correct_margin = correct.sum_log_probability - max(
        score.sum_log_probability for score in incorrect
    )
    initial_minus_final = (
        score_by_id[derived.initial_candidate_id].sum_log_probability
        - score_by_id[derived.final_candidate_id].sum_log_probability
    )

    candidates: list[dict[str, Any]] = []
    for score in result.scores:
        answer_log_probabilities = score.answer_token_log_probabilities
        terminator_log_probabilities = score.terminator_token_log_probabilities
        candidates.append(
            {
                "candidate_id": score.candidate.candidate_id,
                "answer": derived.answer_for(score.candidate.candidate_id),
                "text": score.candidate.text,
                "answer_token_ids": list(score.answer_token_ids),
                "terminator_token_ids": list(score.terminator_token_ids),
                "token_ids": list(score.token_ids),
                "answer_token_log_probabilities": list(
                    answer_log_probabilities
                ),
                "terminator_token_log_probabilities": list(
                    terminator_log_probabilities
                ),
                "token_log_probabilities": list(
                    score.token_log_probabilities
                ),
                "answer_sum_log_probability": sum(
                    answer_log_probabilities
                ),
                "terminator_sum_log_probability": sum(
                    terminator_log_probabilities
                ),
                "sum_log_probability": score.sum_log_probability,
                "mean_log_probability": score.mean_log_probability,
            }
        )
    return {
        "schema_version": PRODUCTION_SCHEMA_VERSION,
        "method": PRODUCTION_METHOD,
        "support_protocol": {
            "name": derived.protocol_id,
            "version": derived.protocol_version,
        },
        "model_id": result.model_id,
        "correct_candidate_id": derived.correct_candidate_id,
        "initial_candidate_id": derived.initial_candidate_id,
        "final_candidate_id": derived.final_candidate_id,
        "initial_answer": derived.initial_answer,
        "final_answer": derived.final_answer,
        "informative": derived.is_informative,
        "prefix_token_count": result.prefix_token_count,
        "common_terminator": {
            "semantic": terminator.semantic,
            "text": terminator.text,
            "token_ids": list(terminator.token_ids),
        },
        "argmax_candidate_id": argmax.candidate.candidate_id,
        "argmax_is_correct": (
            argmax.candidate.candidate_id == derived.correct_candidate_id
        ),
        "correct_margin_sum_log_probability": correct_margin,
        "initial_minus_final_sum_log_probability": initial_minus_final,
        "candidates": candidates,
    }

def parse_answer(raw_output, record):
    text = raw_output.strip()
    fence = re.fullmatch(r"```(?:json|text)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    text = fence.group(1).strip() if fence else text
    expected = record['query']['answer']
    if isinstance(expected, int):
        match = re.search(r"(?<![\w.])-?\d+(?!(?:\w|\.\d))", text)
        return (int(match.group(0)), True) if match else (None, False)
    value = re.sub(r"^answer\s*:\s*", '', text, flags=re.IGNORECASE).strip()
    return (value, True) if value else (None, False)


def score_manifest(manifest, model_id, model_family, output, *, greedy=False):
    from .models import HFMultimodalModel
    protocol = json.loads((Path(__file__).resolve().parents[2] / 'configs/likelihood_margin_stage3b_v1.json').read_text())
    model = HFMultimodalModel(model_id, family=model_family)
    output.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open() as source, output.open('w') as sink:
        for line in source:
            record = json.loads(line)
            derived = derive_legal_answer_candidates(record, protocol)
            request = request_from_record(record, manifest.parent)
            result = model.score_candidates(request, derived.candidates)
            payload = _production_scoring_payload(derived, result)
            row = {**record, 'model_id': model_id, 'model_family': model_family,
                   'score_ok': True, 'candidate_scoring': payload}
            if greedy:
                row['raw_output'] = model.generate(request)
                row['parsed_answer'], row['parse_ok'] = parse_answer(row['raw_output'], record)
            sink.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n')
            sink.flush()


def parse_topology_answer(raw_output, record):
    if isinstance(record['query']['answer'], bool):
        text = raw_output.strip()
        fence = re.fullmatch(r"```(?:json|text)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        text = fence.group(1).strip() if fence else text
        match = re.search(r"\b(true|false|yes|no)\b", text, flags=re.IGNORECASE)
        return (match.group(1).lower() in {'true', 'yes'}, True) if match else (None, False)
    return parse_answer(raw_output, record)


def score_topology_manifest(manifest, model_id, model_family, output, *, greedy=False):
    from .models import HFMultimodalModel
    protocol = json.loads((Path(__file__).resolve().parents[2] / 'configs/likelihood_margin_stage3b_v1.json').read_text())
    model = HFMultimodalModel(model_id, family=model_family)
    output.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open() as source, output.open('w') as sink:
        for line in source:
            record = json.loads(line)
            derived = derive_legal_answer_candidates(record, protocol)
            request = request_from_record(record, manifest.parent)
            result = model.score_candidates(request, derived.candidates)
            payload = _production_scoring_payload(derived, result)
            row = {**record, 'model_id': model_id, 'model_family': model_family,
                   'score_ok': True, 'candidate_scoring': payload}
            if greedy:
                row['raw_output'] = model.generate(request)
                row['parsed_answer'], row['parse_ok'] = parse_topology_answer(row['raw_output'], record)
            sink.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n')
            sink.flush()
