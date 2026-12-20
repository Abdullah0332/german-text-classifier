"""Fine-tune a German DistilBERT for 10kGNAD topic classification."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from gnad.data import DEFAULT_DATA_DIR, LABELS, load_dataset
from gnad.metrics import evaluate, logits_to_predictions, plot_confusion_matrix


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "distilbert-base-german-cased"
    # Counted from the start, so most articles are cut; the model's hard limit is 512.
    max_length: int = 256
    batch_size: int = 16
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    epochs: int = 3
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    val_fraction: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.max_length <= 512:
            raise ValueError("max_length must be between 1 and 512")
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be at least 1")


def split_train_validation(
    train: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a stratified part of the training split for model selection."""
    # Choosing the best epoch on the test split would leak it into the reported score.
    fit, val = train_test_split(
        train, test_size=val_fraction, stratify=train["label_id"], random_state=seed
    )
    return fit.reset_index(drop=True), val.reset_index(drop=True)


def schedule_steps(n_examples: int, batch_size: int, epochs: int, warmup_ratio: float) -> tuple[int, int]:
    """Return (total optimizer steps, warmup steps) for the linear schedule."""
    total = math.ceil(n_examples / batch_size) * epochs
    return total, int(total * warmup_ratio)


def pick_device(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run(config: TrainConfig, data_dir: Path, report_dir: Path, model_dir: Path) -> dict:
    # Imported here so the module and its tested helpers load without torch and transformers.
    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )
    except ImportError as exc:
        raise SystemExit(
            "The fine-tune needs torch and transformers: "
            "pip install -r requirements-train.txt"
        ) from exc

    torch.manual_seed(config.seed)
    device = pick_device(torch)
    print(f"device: {device}")

    train, test = load_dataset(data_dir)
    fit, val = split_train_validation(train, config.val_fraction, config.seed)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)

    def collate(rows: list[tuple[str, int]]) -> dict:
        # Pad to the longest article in the batch, not to max_length, to keep short batches cheap.
        texts, label_ids = zip(*rows)
        batch = tokenizer(
            list(texts),
            truncation=True,
            max_length=config.max_length,
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor(label_ids)
        return batch

    def loader(frame: pd.DataFrame, shuffle: bool) -> DataLoader:
        rows = list(zip(frame["text"], frame["label_id"].tolist()))
        return DataLoader(rows, batch_size=config.batch_size, shuffle=shuffle, collate_fn=collate)

    def predict(frame: pd.DataFrame) -> dict:
        model.eval()
        logits = []
        with torch.no_grad():
            for batch in loader(frame, shuffle=False):
                batch = {key: value.to(device) for key, value in batch.items()}
                logits.append(model(**batch).logits.cpu())
        predictions = logits_to_predictions(torch.cat(logits).numpy())
        return evaluate(frame["label_id"], predictions, LABELS)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    total_steps, warmup_steps = schedule_steps(
        len(fit), config.batch_size, config.epochs, config.warmup_ratio
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = []
    best_val_f1 = -1.0
    train_loader = loader(fit, shuffle=True)
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            loss_sum += loss.item()

        val_result = predict(val)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(train_loader),
                "val_accuracy": val_result["accuracy"],
                "val_macro_f1": val_result["macro_f1"],
            }
        )
        print(history[-1])

        if val_result["macro_f1"] > best_val_f1:
            best_val_f1 = val_result["macro_f1"]
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    # Score the test split once, with the selected checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    test_result = predict(test)

    report = {
        "model": config.model_name,
        "config": asdict(config),
        "device": device,
        "n_fit": len(fit),
        "n_validation": len(val),
        "history": history,
        "best_val_macro_f1": best_val_f1,
        "test": test_result,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_confusion_matrix(
        test_result,
        report_dir / "confusion_matrix.png",
        title=f"{config.model_name}, 10kGNAD test split",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Fine-tune a German transformer on 10kGNAD.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/transformer"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/transformer"))
    parser.add_argument("--model-name", default=defaults.model_name)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args(argv)

    config = TrainConfig(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        seed=args.seed,
    )
    report = run(config, args.data_dir, args.report_dir, args.model_dir)
    print(
        f"test accuracy={report['test']['accuracy']:.4f} "
        f"macro_f1={report['test']['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
