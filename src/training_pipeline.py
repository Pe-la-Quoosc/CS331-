import os
import subprocess
from prefect import task, flow

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@task(name="Pull Data từ DVC", retries=2, retry_delay_seconds=5)
def pull_data():
    print("Đang đồng bộ dữ liệu từ DVC...")
    result = subprocess.run(
        ["dvc", "pull"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(result.stderr)
        raise Exception("Lỗi khi pull data bằng DVC!")

    print("Dữ liệu đã sẵn sàng!")


@task(name="Tiền xử lý dữ liệu")
def preprocess_data():
    print("Đang chạy preprocessing...")

    script_path = os.path.join(
        "src",
        "preprocessing",
        "mini_vqa_v2.py"
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True
    )

    print("Preprocessing hoàn tất!")


@task(name="Train GRU")
def train_gru_model():
    print("Bắt đầu train GRU...")

    script_path = os.path.join(
        "src",
        "training",
        "train_gru.py"
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True
    )

    print("GRU hoàn thành!")


@task(name="Train Transformer")
def train_trans_model():
    print("Bắt đầu train Transformer...")

    script_path = os.path.join(
        "src",
        "training",
        "train_trans.py"
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True
    )

    print("Transformer hoàn thành!")


@task(name="FineTune GRU")
def finetune_gru_model():
    print("Fine-tuning GRU...")

    script_path = os.path.join(
        "src",
        "training",
        "fine_tune_gru.py"
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True
    )

    print("Fine-tune GRU hoàn thành!")


@task(name="FineTune Transformer")
def finetune_trans_model():
    print("Fine-tuning Transformer...")

    script_path = os.path.join(
        "src",
        "training",
        "fine_tune_trans.py"
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True
    )

    print("Fine-tune Transformer hoàn thành!")


@task(name="Evaluate Transformer")
def evaluate_trans_model():
    print("Evaluating Transformer and logging metrics...")

    script_path = os.path.join(
        "src",
        "evaluation",
        "test_trans.py",
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("Transformer evaluation complete!")


@task(name="Evaluate GRU")
def evaluate_gru_model():
    print("Evaluating GRU and logging metrics...")

    script_path = os.path.join(
        "src",
        "evaluation",
        "test_gru.py",
    )

    subprocess.run(
        ["python", script_path],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("GRU evaluation complete!")


@flow(name="VQA_Training_Pipeline")
def pipeline():

    pull_data()

    preprocess_data()

    train_gru_model()

    train_trans_model()

    finetune_gru_model()

    finetune_trans_model()
    


if __name__ == "__main__":
    pipeline()