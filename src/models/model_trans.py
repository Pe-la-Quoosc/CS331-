import torch
from torch import nn
import clip
from transformers import GPT2Model


class VQAModel(nn.Module):
    def __init__(
        self,
        vocab_size=3600,
        question_max_len=16,
        answer_max_len=10,
        hidden_size=256,
        num_layers=1,
        dropout=0.3,
        device="cpu",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        unk_token_id=3,
    ):
        super().__init__()
        self.device = device
        self.question_max_len = question_max_len
        self.answer_max_len = answer_max_len
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.fine_tuning_mode = False

        # Token IDs
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id

        # CLIP model (frozen by default)
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device)
        self.clip_model = self.clip_model.float()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        # GPT-2 model (frozen by default)
        self.gpt2_model = GPT2Model.from_pretrained("distilgpt2")
        self.gpt2_model.to(device)
        for p in self.gpt2_model.parameters():
            p.requires_grad = False

        # Projection layers
        # CLIP encode_image ra (B, 512) → project về (B, H)
        self.img_proj = nn.Linear(512, hidden_size)
        # GPT-2 last_hidden_state ra (B, seq_len, 768) → project về (B, seq_len, H)
        self.q_proj = nn.Linear(768, hidden_size)

        # Gate fusion: img broadcast vào từng token của question sequence
        # input: concat(img_exp, q_seq) shape (B, seq_len, H*2)
        self.gate_layer = nn.Linear(hidden_size * 2, hidden_size)

        # Refinement sau gate — nhận (B, seq_len, H*3)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        # Transformer Decoder
        self.embedding = nn.Embedding(vocab_size + 5, hidden_size)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=8,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)

        # +5 buffer phòng khi seq_len lệch 1-2 token
        self.pos_embedding = nn.Embedding(answer_max_len + 5, hidden_size)

        self.ln_decoder = nn.LayerNorm(hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    # ----------------------------------------------------------------
    # Feature / Fine-tuning switching
    # ----------------------------------------------------------------
    def unfreeze_clip_layers(self, num_layers=2):
        visual = self.clip_model.visual
        blocks = list(visual.transformer.resblocks)
        for block in blocks[-num_layers:]:
            for p in block.parameters():
                p.requires_grad = True
        print(f"Unfrozen last {num_layers} CLIP transformer blocks")

    def unfreeze_gpt2_layers(self, num_layers=1):
        blocks = list(self.gpt2_model.h)
        for block in blocks[-num_layers:]:
            for p in block.parameters():
                p.requires_grad = True
        print(f"Unfrozen last {num_layers} GPT-2 transformer blocks")

    # ----------------------------------------------------------------
    # Encoders
    # ----------------------------------------------------------------
    def encode_image(self, images):
        """
        Output: (B, 512) — CLS token của CLIP ViT, FP32
        """
        if self.fine_tuning_mode:
            img_features = self.clip_model.encode_image(images)
        else:
            with torch.no_grad():
                img_features = self.clip_model.encode_image(images)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        return img_features.float()

    def encode_question(self, input_ids, attention_mask):
        """
        FIX: Giữ nguyên full sequence thay vì mean-pool.
        Output: (B, seq_len, 768) — last hidden state của GPT-2, FP32

        Lý do không pool:
        - memory của Transformer decoder cần shape (B, seq_len, H)
        - cross-attention sẽ attend vào từng token → pool mất thông tin vị trí
        """
        if self.fine_tuning_mode:
            outputs = self.gpt2_model(
                input_ids=input_ids, attention_mask=attention_mask
            )
        else:
            with torch.no_grad():
                outputs = self.gpt2_model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
        # last_hidden_state: (B, seq_len, 768)
        return outputs.last_hidden_state.float()

    # ----------------------------------------------------------------
    # Fusion
    # ----------------------------------------------------------------
    def fuse_features(self, img_features, q_seq):
        """
        FIX: img_features (B, H) broadcast vào toàn bộ question sequence.

        Args:
            img_features : (B, H)       — image embedding sau img_proj
            q_seq        : (B, L, H)    — question sequence sau q_proj

        Returns:
            fused        : (B, L, H)    — memory dùng cho cross-attention
        """
        L = q_seq.size(1)

        # Broadcast img vector vào mỗi time-step của question
        img_exp = img_features.unsqueeze(1).expand(-1, L, -1)  # (B, L, H)

        # Gate: học tỉ lệ pha trộn img vs question ở mỗi token
        x = torch.cat([img_exp, q_seq], dim=-1)  # (B, L, H*2)
        gate = torch.sigmoid(self.gate_layer(x))  # (B, L, H)
        fused = gate * img_exp + (1 - gate) * q_seq  # (B, L, H)

        # Refinement MLP
        fused = self.fusion(torch.cat([fused, x], dim=-1))  # (B, L, H)
        return fused

    # ----------------------------------------------------------------
    # Causal mask
    # ----------------------------------------------------------------
    def generate_square_subsequent_mask(self, sz):
        mask = torch.triu(torch.ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask.to(self.device)

    # ----------------------------------------------------------------
    # Forward
    # ----------------------------------------------------------------
    def forward(self, images, questions, answer_input_ids=None):
        # ===== IMAGE =====
        img_features = self.encode_image(images)  # (B, 512)
        img_features = self.img_proj(img_features).float()  # (B, H)

        # ===== QUESTION =====
        # FIX: (B, seq_len, 768) — không pool
        q_features = self.encode_question(
            questions["input_ids"], questions["attention_mask"]
        )
        q_features = self.q_proj(q_features).float()  # (B, seq_len, H)

        # ===== FUSION → MEMORY =====
        # memory: (B, seq_len, H) — cross-attn attend vào toàn bộ sequence
        memory = self.fuse_features(img_features, q_features)

        # Padding mask: True ở vị trí <pad>, decoder sẽ bỏ qua
        memory_key_padding_mask = questions["attention_mask"] == 0  # (B, seq_len)

        batch_size = images.size(0)

        # ==================================================
        # TRAINING
        # ==================================================
        if answer_input_ids is not None:
            seq_len = answer_input_ids.size(1)

            token_embeddings = self.embedding(answer_input_ids)  # (B, seq_len, H)

            positions = torch.arange(0, seq_len, device=self.device).unsqueeze(0)
            pos_embeddings = self.pos_embedding(positions)  # (1, seq_len, H)

            tgt_embeddings = token_embeddings + pos_embeddings

            tgt_mask = self.generate_square_subsequent_mask(seq_len)

            decoder_output = self.transformer_decoder(
                tgt=tgt_embeddings,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask,  # bỏ qua <pad>
            )

            decoder_output = self.ln_decoder(decoder_output)
            logits = self.output(decoder_output)  # (B, seq_len, vocab)
            return logits

        # ==================================================
        # INFERENCE — autoregressive greedy decode
        # ==================================================
        else:
            generated = torch.full(
                (batch_size, 1),
                self.bos_token_id,
                dtype=torch.long,
                device=self.device,
            )

            for _ in range(self.answer_max_len - 1):
                seq_len = generated.size(1)

                token_embeddings = self.embedding(generated)
                positions = torch.arange(0, seq_len, device=self.device).unsqueeze(0)
                pos_embeddings = self.pos_embedding(positions)
                tgt_embeddings = token_embeddings + pos_embeddings

                tgt_mask = self.generate_square_subsequent_mask(seq_len)

                decoder_output = self.transformer_decoder(
                    tgt=tgt_embeddings,
                    memory=memory,
                    tgt_mask=tgt_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                )

                decoder_output = self.ln_decoder(decoder_output)
                logits = self.output(decoder_output)  # (B, seq_len, vocab)

                next_token_logits = logits[:, -1, :]  # (B, vocab)
                next_tokens = next_token_logits.argmax(dim=-1).unsqueeze(1)  # (B, 1)

                generated = torch.cat([generated, next_tokens], dim=1)

                if (next_tokens == self.eos_token_id).all():
                    break

            return generated
