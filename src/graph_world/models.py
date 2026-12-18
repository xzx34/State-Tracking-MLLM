from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlparse
from .prompts import ModelRequest

@dataclass(frozen=True, slots=True)
class HFModelSpec:
    family: str
    default_model_id: str
    class_name: str
    source_markers: tuple[str, ...]
    chat_template_kwargs: Mapping[str, Any]
    sequence_token_type_field: str | None
MODEL_SPECS: dict[str, HFModelSpec] = {
    "qwen3_5": HFModelSpec(
        family="qwen3_5",
        default_model_id="Qwen/Qwen3.5-9B",
        class_name="Qwen3_5ForConditionalGeneration",
        source_markers=("qwen3.5", "qwen3_5", "qwen35"),
        chat_template_kwargs={"enable_thinking": False},
        sequence_token_type_field="mm_token_type_ids",
    ),
    "qwen3_vl": HFModelSpec(
        family="qwen3_vl",
        default_model_id="Qwen/Qwen3-VL-8B-Instruct",
        class_name="Qwen3VLForConditionalGeneration",
        source_markers=("qwen3-vl", "qwen3_vl", "qwen3vl"),
        # This checkpoint's instruct template has no thinking branch. Do not
        # pass enable_thinking: Qwen3VLProcessor rejects it as an unknown
        # processor kwarg under the pinned Transformers runtime.
        chat_template_kwargs={"add_vision_id": False},
        sequence_token_type_field="mm_token_type_ids",
    ),
    "gemma4": HFModelSpec(
        family="gemma4",
        default_model_id="google/gemma-4-12B-it",
        class_name="Gemma4UnifiedForConditionalGeneration",
        source_markers=("gemma-4", "gemma4"),
        chat_template_kwargs={"enable_thinking": False},
        sequence_token_type_field="mm_token_type_ids",
    ),
}

class HFMultimodalModel:
    def __init__(self, model_source, *, family):
        self.spec = MODEL_SPECS[family]
        self.model_source = model_source
        self.local_files_only = Path(model_source).expanduser().exists()
        self.max_new_tokens = 32
        self._model = self._processor = self._torch = None
        self._resolved_device = 'cuda:0'

    @property
    def model_id(self):
        return self.model_source

    def load(self):
        if self._model is not None:
            return
        import torch
        import transformers
        config = transformers.AutoConfig.from_pretrained(
            self.model_source, local_files_only=self.local_files_only, trust_remote_code=False)
        model_class = getattr(transformers, config.architectures[0])
        load_kwargs = {
            'dtype': torch.bfloat16,
            'device_map': {'': 'cuda:0'},
            'local_files_only': self.local_files_only,
            'low_cpu_mem_usage': True,
            'attn_implementation': 'eager',
            'trust_remote_code': False,
            'use_safetensors': True,
        }
        processor = transformers.AutoProcessor.from_pretrained(
            self.model_source, local_files_only=self.local_files_only, trust_remote_code=False)
        model = model_class.from_pretrained(self.model_source, **load_kwargs)
        model.eval()
        self._processor, self._model, self._torch = processor, model, torch


    def build_messages(self, request: ModelRequest) -> list[dict[str, Any]]:
        if request.ordered_content:
            content: list[dict[str, Any]] = []
            for part in request.ordered_content:
                if part.kind == 'image':
                    content.append({'type': 'image', 'url': _normalize_image(part.value)})
                else:
                    content.append({'type': 'text', 'text': part.value})
            return [{'role': 'user', 'content': content}]
        content: list[dict[str, Any]] = [{'type': 'image', 'url': _normalize_image(image_path)} for image_path in request.image_paths]
        content.append({'type': 'text', 'text': request.render_prompt()})
        return [{'role': 'user', 'content': content}]

    def generate(self, request: ModelRequest) -> str:
        self.load()
        inputs = self._processor.apply_chat_template(self.build_messages(request), tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt', **dict(self.spec.chat_template_kwargs)).to(self._resolved_device)
        input_length = inputs['input_ids'].shape[-1]
        with self._torch.inference_mode():
            generated_ids = self._model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens, return_dict_in_generate=False, use_cache=True)
        generated_only = [row[input_length:] for row in generated_ids]
        decoded = self._processor.batch_decode(generated_only, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return decoded[0].strip()

    def score_candidates(self, request, candidates):
        from .scoring import score_candidates
        return score_candidates(self, request, candidates)

def _normalize_image(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme in {'http', 'https', 'data'}:
        return value
    if parsed.scheme == 'file':
        path = Path(unquote(parsed.path)).expanduser().resolve()
    elif parsed.scheme:
        raise ValueError(f'unsupported image URI scheme: {parsed.scheme}')
    else:
        path = Path(value).expanduser().resolve()
    return str(path)
