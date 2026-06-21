import os
import sys

# Thêm thư mục gốc vào path để import được các module trong src
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(project_root)

import mlflow
import torch
import io
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from transformers import GPT2Tokenizer
from src.models.model_gru import VQAModel
import mlflow.pyfunc
import pandas as pd
import traceback

app = FastAPI(title="VQA FastAPI", description="API dự đoán VQA từ top 2 models trong MLflow")

# Biến toàn cục để giữ 2 models
model_top_1 = None
vocab_top_1 = None
model_top_2 = None
vocab_top_2 = None

def load_checkpoint(run_id: str, device: str):
    """
    Hàm hỗ trợ tải checkpoint từ MLflow Artifacts và khởi tạo mô hình
    """
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    
    # Liệt kê tất cả các artifacts của run_id này để tìm file .pt
    artifacts = client.list_artifacts(run_id)
    pt_files = [a.path for a in artifacts if a.path.endswith('.pt')]
    
    if not pt_files:
        print(f"Lỗi: Không tìm thấy file checkpoint (.pt) nào trong run {run_id}")
        return None
        
    checkpoint_name = pt_files[0]
    print(f"Đang tải checkpoint {checkpoint_name} từ run {run_id}...")
    
    try:
        local_path = mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/{checkpoint_name}")
    except Exception as e:
        print(f"Lỗi tải checkpoint từ run {run_id}: {e}")
        return None
        
    print(f"Tải thành công tại: {local_path}")
    
    # Load state_dict
    checkpoint = torch.load(local_path, map_location=device, weights_only=False)
    
    # Khởi tạo model từ tham số trong checkpoint
    vocab_size = len(checkpoint["vocab"])
    question_max_len = checkpoint.get("question_max_len", 32)
    answer_max_len = checkpoint.get("answer_max_len", 16)
    
    # Kiểm tra xem nó là Transformer hay GRU dựa trên cấu trúc checkpoint
    is_transformer = "transformer_decoder.layers.0.self_attn.in_proj_weight" in checkpoint["model_state_dict"] or "pos_embedding.weight" in checkpoint["model_state_dict"]
    
    if is_transformer:
        print("-> Nhận diện cấu trúc mô hình: Transformer")
        from src.models.model_trans import VQAModel
    else:
        print("-> Nhận diện cấu trúc mô hình: GRU")
        from src.models.model_gru import VQAModel
        
    model = VQAModel(
        vocab_size=vocab_size,
        device=device,
        question_max_len=question_max_len,
        answer_max_len=answer_max_len,
        pad_token_id=checkpoint["pad_token_id"],
        bos_token_id=checkpoint["bos_token_id"],
        eos_token_id=checkpoint["eos_token_id"],
        unk_token_id=checkpoint["unk_token_id"],
    ).to(device)
    
    # Xử lý trường hợp GPT2 đã resize token embedding lúc train (ví dụ thêm [PAD] token)
    gpt2_wte_shape = checkpoint["model_state_dict"].get("gpt2_model.wte.weight")
    if gpt2_wte_shape is not None:
        model.gpt2_model.resize_token_embeddings(gpt2_wte_shape.shape[0], mean_resizing=False)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Reconstruct basic vocab info from checkpoint so we can decode answers later
    idx2word = checkpoint.get("idx2word")
    if idx2word is None:
        vocab_list = checkpoint.get("vocab", [])
        idx2word = {i: w for i, w in enumerate(vocab_list)}
    else:
        # keys may be strings after saving; ensure int keys
        try:
            idx2word = {int(k): v for k, v in idx2word.items()}
        except Exception:
            idx2word = {k: v for k, v in idx2word.items()}

    vocab_info = {
        "idx2word": idx2word,
        "pad_token_id": checkpoint.get("pad_token_id"),
        "bos_token_id": checkpoint.get("bos_token_id"),
        "eos_token_id": checkpoint.get("eos_token_id"),
        "unk_token_id": checkpoint.get("unk_token_id"),
    }

    return model, vocab_info

@app.on_event("startup")
def load_best_models():
    """
    Chạy khi FastAPI khởi động. Tìm top 2 models và tải lên bộ nhớ.
    """
    global model_top_1, model_top_2, vocab_top_1, vocab_top_2
    # Load latest registered GRU and Transformer models from MLflow Model Registry
    db_path = os.path.join(project_root, "mlflow.db").replace("\\", "/")
    # Respect explicit MLflow tracking URI if provided (useful for remote server)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    client = mlflow.tracking.MlflowClient()

    last_registry_errors = {}

    def _load_latest_registered(name):
        if not name:
            return None
        # Try to load by stage first (Production, Staging)
        for stage in ("Production", "Staging"):
            try:
                import mlflow.pytorch
                print(f"Trying to load registered model: {name} stage={stage} ...")
                return mlflow.pytorch.load_model(f"models:/{name}/{stage}")
            except Exception:
                continue

        # fallback: load latest version
        try:
            versions = client.get_latest_versions(name)
            if versions:
                # sort by version number descending
                versions_sorted = sorted(versions, key=lambda v: int(v.version), reverse=True)
                for v in versions_sorted:
                    # First try pyfunc load for this specific version
                    try:
                        print(f"Loading models:/{name}/versions/{v.version} (pyfunc) ...")
                        return mlflow.pyfunc.load_model(f"models:/{name}/{v.version}")
                    except Exception:
                        import traceback

                        last_registry_errors[name] = (
                            last_registry_errors.get(name, [])
                            + [traceback.format_exc()]
                        )
                        # If pyfunc load fails, try to reconstruct model from run checkpoint artifacts
                        try:
                            print(f"Pyfunc load failed for version {v.version}, trying checkpoint fallback (run_id={v.run_id})...")
                            ck_model = load_checkpoint(v.run_id, device="cpu")
                            if ck_model is not None:
                                # ck_model is (model, vocab_info)
                                return ck_model
                        except Exception:
                            last_registry_errors[name] = last_registry_errors.get(name, []) + [f"checkpoint fallback for version {v.version} failed"]
                            continue
        except Exception as e:
            last_registry_errors[os.name] = (last_registry_errors.get(os.name, []) + [traceback.format_exc()])

        print(f"No registered model found for '{name}'")
        return None

    # Names can be provided via env vars; defaults: VQA-GRU and VQA-TRANS
    name_gru = os.environ.get("REGISTERED_MODEL_NAME_GRU", "VQA_GRU_gru")
    name_trans = os.environ.get("REGISTERED_MODEL_NAME_TRANS", "VQA_TRANS_trans")

    print(f"Attempting to load GRU model '{name_gru}' and Transformer model '{name_trans}' from Registry...")
    res1 = _load_latest_registered(name_gru)
    res2 = _load_latest_registered(name_trans)

    # Unpack results: _load_latest_registered may return a pyfunc object or a (model, vocab_info) tuple
    if isinstance(res1, tuple) and len(res1) == 2:
        model_top_1, vocab_top_1 = res1
    else:
        model_top_1 = res1
        # try to extract vocab from pyfunc wrapper if present
        try:
            vocab_top_1 = getattr(model_top_1, "vocab", None)
        except Exception:
            vocab_top_1 = None

    if isinstance(res2, tuple) and len(res2) == 2:
        model_top_2, vocab_top_2 = res2
    else:
        model_top_2 = res2
        try:
            vocab_top_2 = getattr(model_top_2, "vocab", None)
        except Exception:
            vocab_top_2 = None

    if model_top_1 is None and model_top_2 is None:
        print("Warning: No registered GRU or Transformer models loaded from MLflow Registry.")
    # expose last registry errors for diagnostics
    app.state.last_registry_errors = last_registry_errors
    app.state.registry_tracking_uri = mlflow.get_tracking_uri()
    # Store the canonical registered model names used for loading/diagnostics
    app.state.registered_model_names = {"gru": name_gru, "trans": name_trans}

@app.get("/")
def health_check():
    return {"status": "ok", "message": "VQA API is running with top MLflow models."}


@app.get("/models")
def models_status():
    """Diagnostic endpoint: show which models loaded and registry info."""
    info = {
        "tracking_uri": getattr(app.state, "registry_tracking_uri", mlflow.get_tracking_uri()),
        "loaded": {
            "gru": model_top_1 is not None,
            "trans": model_top_2 is not None,
        },
        "errors": getattr(app.state, "last_registry_errors", {}),
        "available_versions": {},
    }

    client = None
    try:
        client = mlflow.tracking.MlflowClient()
    except Exception as e:
        info["client_error"] = str(e)
        return info

    # Use the registered model names determined at startup (fall back to env vars)
    names_map = getattr(app.state, "registered_model_names", None)
    if names_map is None:
        names_map = {
            "gru": os.environ.get("REGISTERED_MODEL_NAME_GRU", "VQA_GRU_gru"),
            "trans": os.environ.get("REGISTERED_MODEL_NAME_TRANS", "VQA_TRANS_trans"),
        }

    for key in ("gru", "trans"):
        reg_name = names_map.get(key)
        if not reg_name:
            info["available_versions"][reg_name] = []
            continue
        try:
            versions = client.get_latest_versions(reg_name)
            # normalize versions to list of dicts with int version and stage
            ver_list = []
            for v in versions:
                try:
                    ver_num = int(v.version)
                except Exception:
                    try:
                        ver_num = int(str(v.version))
                    except Exception:
                        ver_num = v.version
                ver_list.append({"version": ver_num, "stage": v.current_stage})

            info["available_versions"][reg_name] = ver_list
        except Exception as e:
            # keep error messages under the same registry name key
            info["available_versions"][reg_name] = [f"list_versions_error: {e}"]

    return info

@app.post("/predict")
async def predict(question: str = Form(...), image: UploadFile = File(...), model_choice: int = Form(1)):
    """
    API nhận ảnh và câu hỏi, trả về câu trả lời
    - model_choice: 1 (chọn top 1) hoặc 2 (chọn top 2)
    """
    # Choose model and its vocab
    if model_choice == 1:
        selected_model = model_top_1
        selected_vocab = vocab_top_1
    else:
        selected_model = model_top_2
        selected_vocab = vocab_top_2

    if selected_model is None:
        return {"error": f"Mô hình top {model_choice} chưa được tải thành công."}

    # If the loaded object is a pyfunc-style model, call its predict() with a DataFrame
    contents = await image.read()
    # If the loaded object has a predict method but is not our VQAWrapper pyfunc,
    # try to fallback to loading the checkpoint artifacts for the registered model
    if hasattr(selected_model, "predict"):
        is_our_pyfunc = hasattr(selected_model, "vocab") and hasattr(selected_model, "model")
        if not is_our_pyfunc:
            try:
                names_map = getattr(app.state, "registered_model_names", None)
                reg_name = None
                if names_map:
                    reg_name = names_map.get("gru") if model_choice == 1 else names_map.get("trans")
                if reg_name:
                    client = mlflow.tracking.MlflowClient()
                    versions = client.get_latest_versions(reg_name)
                    if versions:
                        latest = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]
                        run_id = latest.run_id
                        print(f"Detected non-pyfunc mlflow wrapper, attempting checkpoint fallback from run {run_id}...")
                        ck = load_checkpoint(run_id, device=("cpu"))
                        if ck is not None:
                            selected_model, selected_vocab = ck
                            # update globals so subsequent requests reuse
                            if model_choice == 1:
                                globals()["model_top_1"] = selected_model
                                globals()["vocab_top_1"] = selected_vocab
                            else:
                                globals()["model_top_2"] = selected_model
                                globals()["vocab_top_2"] = selected_vocab
                        else:
                            print("Checkpoint fallback returned None; will attempt pyfunc.predict anyway.")
            except Exception as e:
                print(f"Checkpoint fallback failed: {e}")

    # proceed to call predict if available
    if hasattr(selected_model, "predict"):
        # Build DataFrame with explicit object dtype to avoid pandas numeric coercion
        try:
            df = pd.DataFrame({"question": [question], "image_bytes": [contents]}, dtype=object)
            res = selected_model.predict(df)
        except Exception as e:
            # Collect diagnostics
            tb1 = traceback.format_exc()
            try:
                dtypes = df.dtypes.apply(lambda x: x.name).to_dict()
            except Exception:
                dtypes = None
            try:
                first_row = df.iloc[0].to_dict()
                first_row_types = {k: type(v).__name__ for k, v in first_row.items()}
            except Exception:
                first_row = None
                first_row_types = None

            print("[pyfunc] initial predict failed:", tb1)
            print("[pyfunc] df dtypes:", dtypes)
            print("[pyfunc] first row types:", first_row_types)

            # Retry with a few alternative wrappers for the image bytes
            tried = []
            last_exc = None
            alt_inputs = []
            # as bytes
            try:
                img_b = bytes(contents) if isinstance(contents, (bytes, bytearray)) else contents
                alt_inputs.append(("bytes", pd.DataFrame({"question": pd.Series([str(question)], dtype=object), "image_bytes": pd.Series([img_b], dtype=object)})))
            except Exception:
                pass
            # as bytearray
            try:
                img_ba = bytearray(contents) if isinstance(contents, (bytes, bytearray)) else contents
                alt_inputs.append(("bytearray", pd.DataFrame({"question": pd.Series([str(question)], dtype=object), "image_bytes": pd.Series([img_ba], dtype=object)})))
            except Exception:
                pass
            # as memoryview
            try:
                img_mv = memoryview(contents) if isinstance(contents, (bytes, bytearray)) else contents
                alt_inputs.append(("memoryview", pd.DataFrame({"question": pd.Series([str(question)], dtype=object), "image_bytes": pd.Series([img_mv], dtype=object)})))
            except Exception:
                pass

            for tag, df_try in alt_inputs:
                try:
                    print(f"[pyfunc] trying alternative input type: {tag}")
                    res = selected_model.predict(df_try)
                    print(f"[pyfunc] predict succeeded with {tag}")
                    break
                except Exception as e2:
                    last_exc = e2
                    print(f"[pyfunc] attempt {tag} failed: {traceback.format_exc()}")
                    tried.append(tag)

            if last_exc is not None and (not alt_inputs or 'res' not in locals()):
                return {
                    "error": f"Pyfunc model prediction failed: {last_exc}",
                    "diagnostics": {
                        "initial_traceback": tb1,
                        "dtypes": dtypes,
                        "first_row_types": first_row_types,
                        "attempted_alternatives": tried,
                    },
                }

        # normalize response
        try:
            if hasattr(res, "to_dict"):
                out = res.to_dict(orient="records")[0]
            else:
                out = res.iloc[0].to_dict()
            out.update({"model_used": f"Top {model_choice} Model"})
            return out
        except Exception as e:
            return {"error": f"Pyfunc model returned unexpected format: {e}"}

    # Fallback: if selected_model is a torch model instance, use previous logic
    device = selected_model.device if hasattr(selected_model, "device") else ("cuda" if torch.cuda.is_available() else "cpu")

    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    try:
        img_tensor = selected_model.clip_preprocess(pil_img)
    except Exception:
        img_tensor = selected_model.clip_preprocess(pil_img)

    if isinstance(img_tensor, torch.Tensor):
        img_tensor = img_tensor.unsqueeze(0).to(device)
    else:
        img_tensor = torch.tensor(img_tensor).unsqueeze(0).to(device)

    tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        try:
            selected_model.gpt2_model.resize_token_embeddings(len(tokenizer))
        except Exception:
            pass

    q_tok = tokenizer(
        question,
        padding="max_length",
        truncation=True,
        max_length=selected_model.question_max_len,
        return_tensors="pt",
    )

    input_ids = q_tok["input_ids"].to(device)
    attention_mask = q_tok["attention_mask"].to(device)

    questions = {"input_ids": input_ids, "attention_mask": attention_mask}

    with torch.no_grad():
        outputs = selected_model(img_tensor, questions)

    if outputs is None:
        return {"error": "Mô hình trả về None."}

    if outputs.dim() == 3:
        token_ids = outputs.argmax(dim=-1)[0].cpu().tolist()
    else:
        token_ids = outputs[0].cpu().tolist()

    idx2word = selected_vocab.get("idx2word") if selected_vocab else None
    pad_id = selected_vocab.get("pad_token_id") if selected_vocab else None
    bos_id = selected_vocab.get("bos_token_id") if selected_vocab else None
    eos_id = selected_vocab.get("eos_token_id") if selected_vocab else None

    words = []
    if idx2word is None:
        answer_text = " ".join([str(t) for t in token_ids])
    else:
        for idx in token_ids:
            if eos_id is not None and idx == eos_id:
                break
            if idx == pad_id or idx == bos_id:
                continue
            words.append(idx2word.get(idx, "<unk>"))
        answer_text = " ".join(words).strip()

    return {
        "question": question,
        "answer": answer_text,
        "model_used": f"Top {model_choice} Model",
        "tokens": token_ids,
    }

@app.get("/debug_artifacts")
def debug_artifacts():

    client = mlflow.tracking.MlflowClient()

    result = {}

    for model_name in ["VQA_GRU_gru", "VQA_TRANS_trans"]:

        versions = client.get_latest_versions(model_name)

        latest = sorted(
            versions,
            key=lambda x: int(x.version),
            reverse=True
        )[0]

        run_id = latest.run_id

        artifacts = client.list_artifacts(run_id)

        result[model_name] = {
            "run_id": run_id,
            "artifacts": [a.path for a in artifacts]
        }

    return result