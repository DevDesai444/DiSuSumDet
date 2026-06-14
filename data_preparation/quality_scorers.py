from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from transformers import AutoModelForSequenceClassification, AutoTokenizer


_NLI_MODEL = "facebook/bart-large-mnli"
_NLI_MAX_LEN = 1024


class NLIScorer:
    def __init__(self, device: str | None = None, batch_size: int = 16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(_NLI_MODEL)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            _NLI_MODEL, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()

        # bart-mnli label order: 0=contradiction, 1=neutral, 2=entailment
        label2id = self.model.config.label2id
        self.entail_idx = label2id.get("entailment", label2id.get("ENTAILMENT", 2))

    @torch.no_grad()
    def score(self, premises: Sequence[str], hypotheses: Sequence[str]) -> List[float]:
        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must be same length")

        out: List[float] = []
        for i in range(0, len(premises), self.batch_size):
            p = list(premises[i : i + self.batch_size])
            h = list(hypotheses[i : i + self.batch_size])

            # TODO: chunked aggregation over long premises. For now we just
            # truncate to model max and score the first chunk.
            enc = self.tokenizer(
                p,
                h,
                truncation="only_first",
                max_length=_NLI_MAX_LEN,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            logits = self.model(**enc).logits.float()
            probs = F.softmax(logits, dim=-1)
            out.extend(probs[:, self.entail_idx].cpu().tolist())
        return out


class RougeScorer:
    def __init__(self, use_stemmer: bool = True):
        self._scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=use_stemmer
        )

    def score(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, List[float]]:
        if len(predictions) != len(references):
            raise ValueError("predictions and references must be same length")
        r1, r2, rl = [], [], []
        for pred, ref in zip(predictions, references):
            s = self._scorer.score(ref, pred)
            r1.append(s["rouge1"].fmeasure)
            r2.append(s["rouge2"].fmeasure)
            rl.append(s["rougeL"].fmeasure)
        return {"rouge1": r1, "rouge2": r2, "rougeL": rl}


def conciseness(summary: str, tokenizer, max_summary_tokens: int = 256) -> float:
    ids = tokenizer(summary, add_special_tokens=False)["input_ids"]
    val = 1.0 - (len(ids) / max_summary_tokens)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def composite_score(
    F: float,
    C: float,
    R: float,
    weights: Tuple[float, float, float] = (0.5, 0.2, 0.3),
) -> float:
    wF, wC, wR = weights
    return wF * F + wC * C + wR * R
