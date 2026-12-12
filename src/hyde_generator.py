from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from src.data_loader import SearchSample


STANDARD_SYSTEM_PROMPT = (
    "You are a search assistant. Given a user's search query, write a concise, realistic "
    "document passage (title and abstract/content) that directly answers the query. "
    "Output only the passage."
)

PERSONA_SYSTEM_PROMPT = (
    "You are a personalized search assistant. Given a user's search query and their reading history, "
    "write a concise, realistic document passage (title and abstract/content) that directly answers "
    "the query while matching the user's specific domain and technical interests. "
    "Output only the passage."
)


class SearchHydeGenerator:
    """Generates k hypothetical documents for Standard-HyDE and Persona-HyDE with JSON caching."""

    def __init__(
        self,
        model_name: str,
        cache_path: str,
        k_docs: int = 5,
        use_4bit: bool = True,
        max_new_tokens: int = 140,
        temperature: float = 0.5,
        mock_mode: bool = False,
    ) -> None:
        self.model_name = model_name
        self.cache_path = Path(cache_path)
        self.k_docs = k_docs
        self.use_4bit = use_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.mock_mode = mock_mode
        self._cache: Dict[str, Dict[str, List[str]]] = self._load_cache()
        self._tokenizer = None
        self._model = None

    def _load_cache(self) -> Dict[str, Dict[str, List[str]]]:
        if self.cache_path.exists():
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _init_slm(self) -> None:
        if self._model is not None or self.mock_mode:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        kwargs: Dict[str, object] = {"device_map": "auto"}
        if self.use_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        self._model.eval()

    def _generate_k(self, system_prompt: str, user_prompt: str, mock_hint: str) -> List[str]:
        if self.mock_mode:
            return [
                f"Hypothetical document {i + 1} for {mock_hint}."
                for i in range(self.k_docs)
            ]

        self._init_slm()
        assert self._tokenizer is not None and self._model is not None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0.0,
                num_return_sequences=self.k_docs,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return [
            self._tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            for seq in outputs
        ]

    def generate_for_samples(
        self,
        samples: List[SearchSample],
        personas: Dict[str, str],
    ) -> Dict[str, Dict[str, List[str]]]:
        """Return {'standard': [...], 'persona': [...]} lists of length k_docs per query_id."""
        missing = [
            s for s in samples
            if s.query_id not in self._cache
            or len(self._cache[s.query_id].get("standard", [])) < self.k_docs
            or len(self._cache[s.query_id].get("persona", [])) < self.k_docs
        ]

        try:
            for sample in tqdm(missing, desc="Generating Standard & Persona HyDE"):
                persona_text = personas[sample.query_id]
                std_docs = self._generate_k(
                    STANDARD_SYSTEM_PROMPT,
                    f"Search Query: {sample.query_text}\n\nRelevant Document Passage:",
                    mock_hint=f"query '{sample.query_text}'",
                )
                pers_docs = self._generate_k(
                    PERSONA_SYSTEM_PROMPT,
                    f"Search Query: {sample.query_text}\n\n{persona_text}\n\nRelevant Document Passage:",
                    mock_hint=f"query '{sample.query_text}' with profile ({persona_text.splitlines()[1]})",
                )
                self._cache[sample.query_id] = {"standard": std_docs, "persona": pers_docs}
                if len(self._cache) % 5 == 0:
                    self._save_cache()
        finally:
            if missing:
                self._save_cache()

        return {s.query_id: self._cache[s.query_id] for s in samples}
