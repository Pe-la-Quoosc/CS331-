import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import GPT2Tokenizer
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from src.models.model_trans import VQAModel
from src.utils.mlflow_tracker import VQATracker


def word_tokenize(text):
    if not isinstance(text, str):
        text = str(text)
    return text.lower().strip().split()


# ==================================================
# 1. VOCABULARY AND DATASET
# ==================================================
class Vocab:
    def __init__(self):
        self.vocab = None
        self.vocab_size = None
        self.word2idx = None
        self.idx2word = None

        # special tokens
        self.pad = "<pad>"
        self.bos = "<bos>"
        self.eos = "<eos>"
        self.unk = "<unk>"

    def build_vocab(self, df, min_freq=1):
        counter = Counter()
        for ans in df["answer"]:
            tokens = word_tokenize(ans)
            counter.update(tokens)

        # Build vocabulary
        vocab = sorted([word for word, freq in counter.items() if freq >= min_freq])
        vocab = [self.pad, self.bos, self.eos, self.unk] + vocab
        word2idx = {word: idx for idx, word in enumerate(vocab)}
        idx2word = {idx: word for word, idx in word2idx.items()}

        self.vocab = vocab
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.vocab_size = len(vocab)

        # Special token IDs for easy reference
        self.pad_token_id = self.word2idx["<pad>"]
        self.bos_token_id = self.word2idx["<bos>"]
        self.eos_token_id = self.word2idx["<eos>"]
        self.unk_token_id = self.word2idx["<unk>"]

    def encoder(self, text, max_len):
        # Tokenize
        tokens = word_tokenize(text)

        # Convert to IDs
        token_ids = [self.word2idx.get(token, self.unk_token_id) for token in tokens]
        token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]

        # Pad or truncate
        if len(token_ids) < max_len:
            token_ids += [self.pad_token_id] * (max_len - len(token_ids))
        else:
            token_ids = token_ids[:max_len]

        return token_ids

    def decoder(self, token_ids):
        tokens = []
        for idx in token_ids:
            if idx == self.eos_token_id:
                break
            if idx in (self.pad_token_id, self.bos_token_id):
                continue
            tokens.append(self.idx2word.get(idx, "<unk>"))
        return " ".join(tokens).strip()


# ==================================================
# 2. VQA DATASET WITH SEPARATE LENGTHS
# ==================================================
class VQADataset(Dataset):
    def __init__(
        self,
        df,
        img_dir,
        question_tokenizer,
        text_processor,
        clip_processor,
        question_max_len=32,
        answer_max_len=16,
    ):  # Different lengths
        self.df = df
        self.img_dir = img_dir
        self.question_tokenizer = question_tokenizer
        self.text_processor = text_processor
        self.clip_processor = clip_processor
        self.question_max_len = question_max_len
        self.answer_max_len = answer_max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_path"])
        image = Image.open(img_path).convert("RGB")
        question = row["question"]
        answer = row["answer"]

        # Tokenize question with question max length
        question_tokenized = self.question_tokenizer(
            question,
            padding="max_length",
            truncation=True,
            max_length=self.question_max_len,
            return_tensors="pt",
        )

        # Tokenize answer with answer max length
        answer_ids = self.text_processor.encoder(answer, max_len=self.answer_max_len)

        # Process image
        image = self.clip_processor(image)

        return {
            "image_path": img_path,
            "image": image,
            "question_ids": question_tokenized["input_ids"].squeeze(0),
            "question_mask": question_tokenized["attention_mask"].squeeze(0),
            "answer_ids": torch.tensor(answer_ids, dtype=torch.long),
        }


# ====================================
# 3. Utility Functions
# ====================================
def save_checkpoint(model, optimizer, epoch, vocab, path):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "vocab": vocab.vocab,
            "word2idx": vocab.word2idx,
            "idx2word": vocab.idx2word,
            "pad_token_id": vocab.pad_token_id,
            "bos_token_id": vocab.bos_token_id,
            "eos_token_id": vocab.eos_token_id,
            "unk_token_id": vocab.unk_token_id,
            "question_max_len": model.question_max_len,
            "answer_max_len": model.answer_max_len,
        },
        path,
    )


def plot_losses(train_losses, val_losses, save_path="loss_plot.png"):
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Validation Loss")
    plt.legend()
    plt.savefig(save_path)
    plt.close()


# ====================================
# 4. Training and Validation Functions
# ====================================
def train_one_epoch(model, dataloader, optimizer, device, scaler, vocab):
    model.train()

    total_loss = 0

    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_token_id,
        label_smoothing=0.1,
    )

    for batch in tqdm(dataloader):

        optimizer.zero_grad(set_to_none=True)

        images = batch["image"].to(device, non_blocking=True)

        questions = {
            "input_ids": batch["question_ids"].to(device, non_blocking=True),
            "attention_mask": batch["question_mask"].to(device, non_blocking=True),
        }

        answers = batch["answer_ids"].to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device == "cuda"),
        ):

            logits = model(
                images,
                questions,
                answer_input_ids=answers,
            )

            shifted_logits = logits[:, :-1, :].contiguous()

            shifted_answers = answers[:, 1:].contiguous()

            loss = criterion(
                shifted_logits.view(-1, shifted_logits.size(-1)),
                shifted_answers.view(-1),
            )

        # skip NaN
        if torch.isnan(loss):
            print("NaN loss detected")
            continue

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        scaler.step(optimizer)

        scaler.update()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate_one_epoch(model, dataloader, device, vocab):

    model.eval()

    total_loss = 0

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_token_id)

    with torch.no_grad():

        for batch in tqdm(dataloader):

            images = batch["image"].to(device, non_blocking=True)

            questions = {
                "input_ids": batch["question_ids"].to(device, non_blocking=True),
                "attention_mask": batch["question_mask"].to(device, non_blocking=True),
            }

            answers = batch["answer_ids"].to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device == "cuda"),
            ):

                logits = model(
                    images,
                    questions,
                    answer_input_ids=answers,
                )

                shifted_logits = logits[:, :-1, :].contiguous()

                shifted_answers = answers[:, 1:].contiguous()

                loss = criterion(
                    shifted_logits.view(-1, shifted_logits.size(-1)),
                    shifted_answers.view(-1),
                )

            total_loss += loss.item()

    return total_loss / len(dataloader)


# ====================================
# 5. Main Training Loop
# ====================================
def main():

    print()
    print("# =================================================")
    print("# VQA: Feature Extraction")
    print("# =================================================")
    print()

    # Seeding
    import random
    import numpy as np

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Paths
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    DATA_DIR = os.path.join(PROJECT_ROOT, "data/processed/mini_vqa_v2")
    CSV_PATH = os.path.join(DATA_DIR, "metadata.csv")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results/feature_extraction_trans")
    CHECKPOINT_PATH = os.path.join(
        PROJECT_ROOT, "checkpoints/feature_extraction_trans.pt"
    )
    LOG_CSV = os.path.join(OUTPUT_DIR, "train_log.csv")
    LOSS_GRAPH_PATH = os.path.join(OUTPUT_DIR, "loss_plot.png")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Hyperparameters from Config
    import yaml

    config_path = os.path.join(PROJECT_ROOT, "configs", "train_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    batch_size = config["training"]["batch_size"]
    learning_rate = float(config["training"]["learning_rate"])
    num_epochs = config["training"]["num_epochs"]
    patience = config["training"]["patience"]
    question_max_len = config["dataset"]["question_max_len"]
    answer_max_len = config["dataset"]["answer_max_len"]
    min_freq_val = config["dataset"].get("min_freq", 2)
    test_split = config["dataset"].get("test_split", 0.2)
    val_split = config["dataset"].get("val_split", 0.5)
    answer_max_len = 10

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load CSV
    metadata = pd.read_csv(CSV_PATH)

    print(
        f"Using: question_max_len={question_max_len}, answer_max_len={answer_max_len}"
    )

    # Answer vocabulary
    vocab = Vocab()
    vocab.build_vocab(metadata, min_freq=min_freq_val)
    answer_vocab_size = len(vocab.vocab)
    print(f"Answer Vocab Size: {answer_vocab_size}")

    # Split: 80% train, 10% val, 10% test
    train_df, test_df = train_test_split(
        metadata, test_size=test_split, random_state=42
    )
    val_df, test_df = train_test_split(test_df, test_size=val_split, random_state=42)
    print(
        f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}"
    )
    print()

    # Model with separate lengths
    model = VQAModel(
        vocab_size=answer_vocab_size,
        device=device,
        question_max_len=question_max_len,
        answer_max_len=answer_max_len,
        pad_token_id=vocab.pad_token_id,
        bos_token_id=vocab.bos_token_id,
        eos_token_id=vocab.eos_token_id,
        unk_token_id=vocab.unk_token_id,
    ).to(device)

    # Tokenizers and processors
    clip_processor = model.clip_preprocess
    question_tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")

    # Add PAD token if missing
    if question_tokenizer.pad_token is None:
        question_tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.gpt2_model.resize_token_embeddings(
            len(question_tokenizer), mean_resizing=False
        )

    # Datasets with separate lengths
    train_dataset = VQADataset(
        train_df,
        DATA_DIR,
        question_tokenizer,
        vocab,
        clip_processor=clip_processor,
        question_max_len=question_max_len,
        answer_max_len=answer_max_len,
    )
    val_dataset = VQADataset(
        val_df,
        DATA_DIR,
        question_tokenizer,
        vocab,
        clip_processor=clip_processor,
        question_max_len=question_max_len,
        answer_max_len=answer_max_len,
    )

    # # DataLoaders
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device == "cuda" else False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler(device)
    # Training parameters
    best_val_loss = np.inf
    counter = 0
    logs = []
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # ---- MLflow Tracking ----
    tracker = VQATracker(
        experiment_name="VQA_TRANS",
        run_name="feature_extraction",
        tags={"model": "transformer", "phase": "training"},
    )
    tracker.log_params(config)
    # -------------------------

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, scaler, vocab
        )
        val_loss = validate_one_epoch(model, val_loader, device, vocab)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr}"
        )

        tracker.log_epoch(epoch + 1, train_loss, val_loss, lr=current_lr)

        scheduler.step()

        # Save checkpoint if improved
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, vocab, CHECKPOINT_PATH)
            print("Checkpoint saved!")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered!")
                break

        logs.append([epoch + 1, train_loss, val_loss, current_lr])

    # Save CSV log
    log_df = pd.DataFrame(logs, columns=["epoch", "train_loss", "val_loss", "lr"])
    log_df.to_csv(LOG_CSV, index=False)

    # Plot losses
    plot_losses([x[1] for x in logs], [x[2] for x in logs], save_path=LOSS_GRAPH_PATH)

    # Ensure vocab and config saved and logged
    vocab_json_path = os.path.abspath(os.path.join(OUTPUT_DIR, "vocab.json"))
    vocab_dict = {
        "vocab": vocab.vocab,
        "word2idx": vocab.word2idx,
        "idx2word": {str(k): v for k, v in vocab.idx2word.items()},
        "pad_token_id": vocab.pad_token_id,
        "bos_token_id": vocab.bos_token_id,
        "eos_token_id": vocab.eos_token_id,
        "unk_token_id": vocab.unk_token_id,
    }
    with open(vocab_json_path, "w", encoding="utf-8") as f:
        import json

        json.dump(vocab_dict, f, ensure_ascii=False, indent=2)

    # Copy config file into output dir for provenance
    config_src = os.path.abspath(config_path)
    config_dest = os.path.abspath(os.path.join(OUTPUT_DIR, "config.yaml"))
    try:
        import shutil

        shutil.copy(config_src, config_dest)
    except Exception:
        config_dest = None

    # ---- Log artifacts & finalize MLflow ----
    tracker.log_best_val_loss(best_val_loss)
    tracker.log_artifact(CHECKPOINT_PATH)
    tracker.log_artifact(LOG_CSV)
    tracker.log_artifact(LOSS_GRAPH_PATH)
    # log vocab and config
    tracker.log_artifact(vocab_json_path)
    if config_dest and os.path.exists(config_dest):
        tracker.log_artifact(config_dest)
    tracker.end()
    # -----------------------------------------

    print("Training complete!")


if __name__ == "__main__":
    main()
