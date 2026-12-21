"""
Dataset loading and formatting for MoE-LUT experiments:
- Task A (`task_a`): Text-to-SQL with strict JSON output format (`{"sql": "..."}`)
  — tests format/skill routing specialization.
- Task B (`task_b`): New Knowledge QA (synthetic post-cutoff factual QA)
  — tests whether pure routing remapping vs weight updates can encode novel facts.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class QAExample:
    prompt: str
    target: str
    task: str
    meta: Dict[str, Any]


class SimpleMockTokenizer:
    """Deterministic byte-level tokenizer for local CPU Mock tests without HF Hub."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = max(vocab_size, 260)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [b + 4 for b in text.encode("utf-8", errors="ignore")]
        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            tid_int = int(tid)
            if skip_special_tokens and tid_int in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                continue
            if tid_int >= 4:
                b = tid_int - 4
                if 0 <= b < 256:
                    raw.append(b)
        return raw.decode("utf-8", errors="ignore")

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: Optional[str] = None,
    ) -> Dict[str, Any]:
        ids = self.encode(text, add_special_tokens=False)
        if truncation:
            ids = ids[:max_length]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def format_task_a_example(question: str, context: str, answer_sql: str) -> QAExample:
    """Format a Text-to-SQL item requiring strict JSON output."""
    prompt = (
        "### System\n"
        "You are a SQL expert. Output ONLY a valid JSON object with a single key \"sql\".\n"
        f"### Schema\n{context.strip()}\n"
        f"### Question\n{question.strip()}\n"
        "### JSON Response\n"
    )
    target = json.dumps({"sql": answer_sql.strip()}, ensure_ascii=False)
    return QAExample(prompt=prompt, target=target, task="task_a", meta={"sql": answer_sql.strip()})


def format_task_b_example(question: str, answer: str, entity: str = "") -> QAExample:
    """Format a New Knowledge QA item with concise exact-match target."""
    prompt = (
        "### System\n"
        "Answer the following factual question concisely with the exact answer only.\n"
        f"### Question\n{question.strip()}\n"
        "### Answer\n"
    )
    return QAExample(prompt=prompt, target=answer.strip(), task="task_b", meta={"entity": entity})


def _generate_synthetic_task_a(num_samples: int, seed: int = 42) -> List[QAExample]:
    """Deterministic synthetic Text-to-SQL / Strict JSON examples for offline/mock runs."""
    rng = random.Random(seed)
    tables = [
        ("employees", "CREATE TABLE employees (id INT, name VARCHAR, dept VARCHAR, salary INT)"),
        ("orders", "CREATE TABLE orders (order_id INT, customer VARCHAR, amount FLOAT, status VARCHAR)"),
        ("products", "CREATE TABLE products (sku VARCHAR, category VARCHAR, price FLOAT, stock INT)"),
        ("students", "CREATE TABLE students (sid INT, name VARCHAR, major VARCHAR, gpa FLOAT)"),
    ]
    depts = ["engineering", "research", "sales", "finance", "legal"]
    statuses = ["paid", "shipped", "pending", "cancelled"]
    categories = ["gpu", "storage", "network", "sensor"]
    majors = ["cs", "math", "physics", "bio"]

    examples: List[QAExample] = []
    for i in range(num_samples):
        tname, schema = tables[i % len(tables)]
        if tname == "employees":
            dept = depts[rng.randrange(len(depts))]
            thresh = 80000 + rng.randrange(0, 6) * 10000
            q = f"List names of employees in {dept} earning more than {thresh}."
            sql = f"SELECT name FROM employees WHERE dept = '{dept}' AND salary > {thresh}"
        elif tname == "orders":
            st = statuses[rng.randrange(len(statuses))]
            q = f"Count total orders with status {st}."
            sql = f"SELECT COUNT(*) FROM orders WHERE status = '{st}'"
        elif tname == "products":
            cat = categories[rng.randrange(len(categories))]
            q = f"Find average price of products in category {cat}."
            sql = f"SELECT AVG(price) FROM products WHERE category = '{cat}'"
        else:
            maj = majors[rng.randrange(len(majors))]
            q = f"Get names of students majoring in {maj} ordered by GPA descending."
            sql = f"SELECT name FROM students WHERE major = '{maj}' ORDER BY gpa DESC"
        examples.append(format_task_a_example(q, schema, sql))
    return examples


def _generate_synthetic_task_b(num_samples: int, seed: int = 42) -> List[QAExample]:
    """Deterministic post-cutoff synthetic New Knowledge QA benchmark."""
    rng = random.Random(seed)
    prefixes = ["Zeph", "Kaly", "Vorn", "Tali", "Orin", "Solv", "Nexo", "Aure", "Bryn", "Cael"]
    suffixes = ["ium", "on", "ara", "is", "en", "or", "ux", "al", "et", "os"]
    cities = ["Nova-Vega", "Kestrel-Bay", "Helios-Prime", "Arcturus-Port", "Lumen-Crest", "Cinder-Vale"]
    fields = ["photonic routing", "cryogenic synthesis", "quantum lattice", "bio-catalysis"]

    examples: List[QAExample] = []
    for i in range(num_samples):
        entity = f"{prefixes[i % len(prefixes)]}{suffixes[(i // len(prefixes)) % len(suffixes)]}-{100 + i}"
        year = 2027 + (i % 8)
        city = cities[rng.randrange(len(cities))]
        field = fields[rng.randrange(len(fields))]
        code = f"NX-{1000 + (i * 37) % 8999}"

        q_type = i % 3
        if q_type == 0:
            q = f"In what city was the {entity} {field} protocol ratified in {year}?"
            ans = city
        elif q_type == 1:
            q = f"What is the registry identifier assigned to the {entity} discovery?"
            ans = code
        else:
            q = f"In which year was the {entity} benchmark first deployed at {city}?"
            ans = str(year)
        examples.append(format_task_b_example(q, ans, entity=entity))
    return examples


def load_raw_examples(
    task: str,
    config: Dict[str, Any],
    seed: int = 42,
) -> Tuple[List[QAExample], List[QAExample]]:
    """Load `(train_examples, eval_examples)` for `task_a` or `task_b`."""
    ds_root = config.get("datasets", {})
    use_mock = bool(ds_root.get("use_mock_data", False))
    task_cfg = ds_root.get(task, {})
    n_train = int(task_cfg.get("max_train_samples", 200))
    n_eval = int(task_cfg.get("max_eval_samples", 50))
    total_needed = n_train + n_eval

    examples: List[QAExample] = []

    if task == "task_a":
        hf_name = task_cfg.get("hf_dataset")
        if not use_mock and hf_name:
            try:
                from datasets import load_dataset

                split = task_cfg.get("split", "train")
                ds = load_dataset(hf_name, split=split)
                ds = ds.shuffle(seed=seed)
                limit = min(total_needed, len(ds))
                for row in ds.select(range(limit)):
                    examples.append(
                        format_task_a_example(
                            question=str(row.get("question", "")),
                            context=str(row.get("context", "")),
                            answer_sql=str(row.get("answer", "")),
                        )
                    )
            except Exception as exc:
                print(f"[dataset_loader] HF dataset '{hf_name}' unavailable ({exc}); falling back to synthetic Task A.")
                examples = _generate_synthetic_task_a(total_needed, seed=seed)
        else:
            examples = _generate_synthetic_task_a(total_needed, seed=seed)

    elif task == "task_b":
        hf_name = task_cfg.get("hf_dataset")
        if not use_mock and hf_name:
            try:
                from datasets import load_dataset

                split = task_cfg.get("split", "train")
                ds = load_dataset(hf_name, split=split).shuffle(seed=seed)
                limit = min(total_needed, len(ds))
                for row in ds.select(range(limit)):
                    q = str(row.get("question", row.get("prompt", "")))
                    a = str(row.get("answer", row.get("target", "")))
                    examples.append(format_task_b_example(q, a))
            except Exception as exc:
                print(f"[dataset_loader] HF dataset '{hf_name}' unavailable ({exc}); falling back to synthetic Task B.")
                examples = _generate_synthetic_task_b(total_needed, seed=seed)
        else:
            examples = _generate_synthetic_task_b(total_needed, seed=seed)
    else:
        raise ValueError(f"Unknown task '{task}'. Expected 'task_a' or 'task_b'.")

    train_split = examples[:n_train]
    eval_split = examples[n_train : n_train + n_eval]
    if not eval_split:
        eval_split = examples[: max(1, min(n_eval, len(examples)))]
    return train_split, eval_split


class PromptTargetDataset(Dataset):
    """Causal LM dataset with `-100` label masking on prompt tokens."""

    def __init__(
        self,
        examples: Sequence[QAExample],
        tokenizer: Any,
        max_seq_length: int = 512,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.eos_id = getattr(tokenizer, "eos_token_id", None)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        ex = self.examples[idx]
        prompt_ids = self.tokenizer.encode(ex.prompt, add_special_tokens=False)
        target_ids = self.tokenizer.encode(ex.target, add_special_tokens=False)
        if self.eos_id is not None:
            target_ids = target_ids + [int(self.eos_id)]

        # Truncate prompt first if combined length exceeds max_seq_length
        max_prompt_len = max(16, self.max_seq_length - len(target_ids))
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        input_ids = (prompt_ids + target_ids)[: self.max_seq_length]
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class CausalLMCollator:
    """Right-padding collator for variable-length causal LM batches."""

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def build_dataloaders(
    task: str,
    tokenizer: Any,
    config: Dict[str, Any],
    train_batch_size: int = 4,
    eval_batch_size: int = 8,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[QAExample], List[QAExample]]:
    """Construct train/eval DataLoaders along with raw examples for EM generation."""
    train_raw, eval_raw = load_raw_examples(task, config, seed=seed)
    max_len = int(config.get("datasets", {}).get(task, {}).get("max_seq_length", 512))

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    train_ds = PromptTargetDataset(train_raw, tokenizer, max_seq_length=max_len)
    eval_ds = PromptTargetDataset(eval_raw, tokenizer, max_seq_length=max_len)
    collator = CausalLMCollator(pad_token_id=pad_id)

    train_loader = DataLoader(train_ds, batch_size=train_batch_size, shuffle=True, collate_fn=collator)
    eval_loader = DataLoader(eval_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collator)
    return train_loader, eval_loader, train_raw, eval_raw
