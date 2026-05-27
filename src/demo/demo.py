import os
import sys

# Thêm bản vá (monkey patch) để sửa lỗi tương thích của thư viện CLIP với Python 3.12
import pkgutil

if not hasattr(pkgutil, "ImpImporter"):

    class DummyImpImporter:
        pass

    pkgutil.ImpImporter = DummyImpImporter

import torch
import streamlit as st
from PIL import Image
from transformers import GPT2Tokenizer

# ==========================================
# Cấu hình đường dẫn
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DECODE_DIR = os.path.join(BASE_DIR, "decode")

# Tùy chỉnh đường dẫn checkpoint của bạn ở đây nếu khác
ORIGINAL_CHECKPOINT = os.path.join(
    BASE_DIR, "output", "fine_tuning", "vqa_checkpoint.pt"
)
TRANSFORMER_CHECKPOINT = os.path.join(
    DECODE_DIR, "output", "fine_tuning", "vqa_checkpoint.pt"
)

# ==========================================
# Import các models từ 2 thư mục
# ==========================================
# 1. Original Model (Thư mục gốc)
from src.models.model_gru import VQAModel as OriginalVQAModel
from train import Vocab as OriginalVocab

# 2. Transformer Model (Thư mục decode)
from decode.model import VQAModel as TransformerVQAModel
from decode.train import Vocab as TransformerVocab


# ==========================================
# Các hàm tải model & dữ liệu
# ==========================================
@st.cache_resource
def load_tokenizer():
    tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    return tokenizer


@st.cache_resource
def load_model(model_type):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer()

    if model_type == "Original (GRU)":
        checkpoint_path = ORIGINAL_CHECKPOINT
        VQAModelClass = OriginalVQAModel
        VocabClass = OriginalVocab
    else:
        checkpoint_path = TRANSFORMER_CHECKPOINT
        VQAModelClass = TransformerVQAModel
        VocabClass = TransformerVocab

    if not os.path.exists(checkpoint_path):
        return (
            None,
            None,
            f"Không tìm thấy checkpoint:\n{checkpoint_path}",
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)

        question_max_len = checkpoint.get("question_max_len", 16)
        answer_max_len = checkpoint.get("answer_max_len", 10)

        # ==========================================
        # LOAD VOCAB
        # ==========================================
        vocab = VocabClass()

        vocab.vocab = checkpoint["vocab"]
        vocab.word2idx = checkpoint["word2idx"]
        vocab.idx2word = checkpoint["idx2word"]

        vocab.pad_token_id = checkpoint["pad_token_id"]
        vocab.bos_token_id = checkpoint["bos_token_id"]
        vocab.eos_token_id = checkpoint["eos_token_id"]
        vocab.unk_token_id = checkpoint["unk_token_id"]

        # ==========================================
        # FIX VOCAB SIZE MISMATCH
        # ==========================================
        vocab.vocab_size = len(vocab.idx2word)

        print("Vocab size:", vocab.vocab_size)

        # ==========================================
        # INIT MODEL
        # ==========================================
        model = VQAModelClass(
            vocab_size=vocab.vocab_size,
            device=device,
            question_max_len=question_max_len,
            answer_max_len=answer_max_len,
            pad_token_id=vocab.pad_token_id,
            bos_token_id=vocab.bos_token_id,
            eos_token_id=vocab.eos_token_id,
            unk_token_id=vocab.unk_token_id,
        ).to(device)

        # Resize GPT2 embedding
        model.gpt2_model.resize_token_embeddings(len(tokenizer))

        # ==========================================
        # LOAD WEIGHTS
        # ==========================================
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        model.eval()

        print("Model loaded successfully!")

        return model, vocab, question_max_len

    except Exception as e:
        import traceback

        traceback.print_exc()

        return None, None, f"Lỗi khi load mô hình:\n{str(e)}"


# ==========================================
# Hàm dự đoán
# ==========================================
def predict(image, question_text, model, vocab, tokenizer, question_max_len):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Xử lý Image bằng preprocess của CLIP
    img_tensor = model.clip_preprocess(image).unsqueeze(0).to(device)

    # 2. Xử lý Question bằng GPT-2 Tokenizer
    question_tokenized = tokenizer(
        question_text,
        padding="max_length",
        truncation=True,
        max_length=question_max_len,
        return_tensors="pt",
    )

    questions = {
        "input_ids": question_tokenized["input_ids"].to(device),
        "attention_mask": question_tokenized["attention_mask"].to(device),
    }

    # 3. Chạy model dự đoán
    with torch.no_grad():
        # Gọi mô hình với answer_input_ids=None để tự sinh từ (autoregressive)
        pred_ids = model(img_tensor, questions, answer_input_ids=None)

    pred_token_ids = pred_ids[0].cpu().tolist()

    # 4. Cắt chuỗi tại ký tự EOS
    if vocab.eos_token_id in pred_token_ids:
        eos_idx = pred_token_ids.index(vocab.eos_token_id)
        pred_token_ids = pred_token_ids[: eos_idx + 1]

    # 5. Giải mã tokens thành string
    answer = vocab.decoder(pred_token_ids)
    return answer


# ==========================================
# Giao diện Streamlit
# ==========================================
def main():
    st.set_page_config(page_title="VQA Demo", page_icon="👁️", layout="wide")
    st.title("👁️ Visual Question Answering (VQA)")
    st.markdown("Web App Demo cho bài toán Hỏi - Đáp trên Ảnh (Sử dụng CLIP + GPT-2)")

    # --- Sidebar ---
    st.sidebar.header("Cấu hình Model")
    model_option = st.sidebar.selectbox(
        "Chọn kiến trúc Decoder:", ("Transformer Decoder", "Original (GRU)")
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Hướng dẫn:**\n"
        "1. Upload một bức ảnh.\n"
        "2. Nhập câu hỏi (tiếng Anh).\n"
        "3. Bấm **Dự đoán**."
    )

    # --- Load Model ---
    with st.spinner(f"Đang tải mô hình {model_option}..."):
        model, vocab, q_max_len = load_model(model_option)

    # Kiểm tra lỗi load model (thông báo lỗi nằm ở biến thứ 3)
    if model is None:
        st.error(q_max_len)
        st.stop()

    tokenizer = load_tokenizer()

    # --- Main Content ---
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("1. Tải ảnh lên")
        uploaded_file = st.file_uploader(
            "Chọn ảnh (JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Ảnh đầu vào", use_container_width=True)

    with col2:
        st.subheader("2. Câu hỏi & Trả lời")
        question = st.text_input(
            "Nhập câu hỏi:", placeholder="Ví dụ: What color is the car?"
        )

        if st.button("Dự đoán (Predict)", type="primary"):
            if uploaded_file is None:
                st.warning("⚠️ Vui lòng upload ảnh trước!")
            elif not question.strip():
                st.warning("⚠️ Vui lòng nhập câu hỏi!")
            else:
                with st.spinner("Đang phân tích ảnh và suy luận..."):
                    answer = predict(
                        image, question, model, vocab, tokenizer, q_max_len
                    )

                st.success("Hoàn thành!")
                st.markdown("### 🤖 Trả lời:")
                st.info(f"**{answer}**")


if __name__ == "__main__":
    main()
