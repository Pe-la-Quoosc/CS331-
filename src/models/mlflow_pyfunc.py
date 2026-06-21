import json
import io
from PIL import Image
import torch
import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel


class VQAWrapper(PythonModel):
    """
    MLflow pyfunc wrapper for VQA models.

    Expects artifacts: 'checkpoint' (pth/pt), 'vocab' (json), optional 'config' (yaml)

    The `predict` method accepts a pandas.DataFrame with columns:
      - 'question': string
      - 'image_bytes': bytes (raw image bytes)

    Returns a DataFrame with columns: 'question','answer','tokens'
    """

    def load_context(self, context):
        # artifacts provided when logging the model
        artifacts = context.artifacts
        ckpt_path = artifacts.get("checkpoint")
        vocab_path = artifacts.get("vocab")

        # load checkpoint
        ckpt = torch.load(ckpt_path, map_location="cpu")

        # detect model class
        is_transformer = (
            "transformer_decoder.layers.0.self_attn.in_proj_weight" in ckpt.get("model_state_dict", {})
            or "pos_embedding.weight" in ckpt.get("model_state_dict", {})
        )

        if is_transformer:
            from src.models.model_trans import VQAModel
        else:
            from src.models.model_gru import VQAModel

        vocab_size = len(ckpt.get("vocab", []))
        question_max_len = ckpt.get("question_max_len", 32)
        answer_max_len = ckpt.get("answer_max_len", 16)

        model = VQAModel(
            vocab_size=vocab_size,
            device="cpu",
            question_max_len=question_max_len,
            answer_max_len=answer_max_len,
            pad_token_id=ckpt.get("pad_token_id"),
            bos_token_id=ckpt.get("bos_token_id"),
            eos_token_id=ckpt.get("eos_token_id"),
            unk_token_id=ckpt.get("unk_token_id"),
        )

        # resize embeddings if needed
        gpt2_wte_shape = ckpt.get("model_state_dict", {}).get("gpt2_model.wte.weight")
        if gpt2_wte_shape is not None:
            try:
                model.gpt2_model.resize_token_embeddings(gpt2_wte_shape.shape[0], mean_resizing=False)
            except Exception:
                pass

        model.load_state_dict(ckpt.get("model_state_dict", {}))
        model.eval()

        # store
        self.model = model
        self.clip_preprocess = model.clip_preprocess

        # tokenizer
        try:
            from transformers import GPT2Tokenizer

            tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
            if tokenizer.pad_token is None:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                try:
                    model.gpt2_model.resize_token_embeddings(len(tokenizer))
                except Exception:
                    pass
            self.tokenizer = tokenizer
        except Exception:
            self.tokenizer = None

        # vocab
        if vocab_path:
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab = json.load(f)
        else:
            self.vocab = {"idx2word": {}, "pad_token_id": None, "bos_token_id": None, "eos_token_id": None}

    def _decode(self, token_ids):
        idx2word = self.vocab.get("idx2word") or {}
        pad = self.vocab.get("pad_token_id")
        bos = self.vocab.get("bos_token_id")
        eos = self.vocab.get("eos_token_id")

        words = []
        for idx in token_ids:
            if eos is not None and idx == eos:
                break
            if idx == pad or idx == bos:
                continue
            # idx2word keys might be strings
            if isinstance(next(iter(idx2word.keys()), None), str):
                words.append(idx2word.get(str(idx), "<unk>"))
            else:
                words.append(idx2word.get(idx, "<unk>"))
        return " ".join(words).strip()

    def predict(self, context, model_input):
        # model_input: DataFrame with 'question' and 'image_bytes' columns
        results = []

        for _, row in model_input.iterrows():
            q = row.get("question", "")
            img_bytes = row.get("image_bytes")

            if isinstance(img_bytes, (bytes, bytearray)):
                pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            else:
                # try to handle path-like
                pil = Image.open(img_bytes).convert("RGB")

            img_tensor = self.clip_preprocess(pil)
            if isinstance(img_tensor, torch.Tensor):
                img_tensor = img_tensor.unsqueeze(0)
            else:
                img_tensor = torch.tensor(img_tensor).unsqueeze(0)

            if self.tokenizer is not None:
                q_tok = self.tokenizer(q, padding="max_length", truncation=True, max_length=self.model.question_max_len, return_tensors="pt")
                input_ids = q_tok["input_ids"]
                attention_mask = q_tok["attention_mask"]
                questions = {"input_ids": input_ids, "attention_mask": attention_mask}
            else:
                questions = {"input_ids": torch.zeros((1, self.model.question_max_len), dtype=torch.long), "attention_mask": torch.ones((1, self.model.question_max_len), dtype=torch.long)}

            with torch.no_grad():
                out = self.model(img_tensor, questions)

            if out is None:
                results.append({"question": q, "answer": "", "tokens": []})
                continue

            if out.dim() == 3:
                token_ids = out.argmax(dim=-1)[0].cpu().tolist()
            else:
                token_ids = out[0].cpu().tolist()

            answer = self._decode(token_ids)
            results.append({"question": q, "answer": answer, "tokens": token_ids})

        return pd.DataFrame(results)
