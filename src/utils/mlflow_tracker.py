import os
import mlflow
from typing import Any, Dict, Optional


class VQATracker:
    """
    Wrapper tổng quát cho MLflow dành cho các kịch bản train/finetune VQA.

    Parameters
    ----------
    experiment_name : str
        Tên experiment trên MLflow UI.
    run_name : str, optional
        Tên run cụ thể (hiển thị trong MLflow UI).
    tracking_uri : str, optional
        Đường dẫn lưu MLflow runs. Mặc định là ``./mlruns`` trong thư mục gốc dự án.
    tags : dict, optional
        Các tag tuỳ ý gắn vào run (ví dụ: ``{"model": "gru", "phase": "training"}``).
    enabled : bool, optional
        Bật/tắt tracking mà không cần sửa code (mặc định True).
    """

    def __init__(
        self,
        experiment_name: str,
        run_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        tags: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self._run = None

        if not self.enabled:
            return

        # Xác định tracking URI
        if tracking_uri is None:
            # Mặc định: SQLite DB trong project root (được hỗ trợ đầy đủ trên Windows)
            project_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../")
            )
            db_path = os.path.join(project_root, "mlflow.db").replace("\\", "/")
            tracking_uri = f"sqlite:///{db_path}"

        mlflow.set_tracking_uri(tracking_uri)
        # Ensure the requested experiment exists and is not deleted. If the
        # experiment was deleted, attempt to restore it; if restore fails,
        # fall back to creating a new experiment name with a timestamp suffix.
        try:
            client = mlflow.tracking.MlflowClient()
            exp = client.get_experiment_by_name(experiment_name)
            if exp is not None and getattr(exp, "lifecycle_stage", None) == "deleted":
                try:
                    client.restore_experiment(exp.experiment_id)
                    print(f"[MLflow] Restored deleted experiment: {experiment_name}")
                except Exception:
                    import time

                    suffix = int(time.time())
                    original_name = experiment_name
                    experiment_name = f"{original_name}_{suffix}"
                    print(
                        f"[MLflow] Could not restore experiment '{original_name}', using new experiment '{experiment_name}'"
                    )
            mlflow.set_experiment(experiment_name)
        except Exception:
            # If anything goes wrong with the client/restore path, try
            # the simple set_experiment as a last resort and let mlflow
            # surface any final errors.
            mlflow.set_experiment(experiment_name)

        self._run = mlflow.start_run(run_name=run_name, tags=tags or {})
        print(f"[MLflow] Experiment  : {experiment_name}")
        print(f"[MLflow] Run name    : {self._run.info.run_name}")
        print(f"[MLflow] Run ID      : {self._run.info.run_id}")
        print(f"[MLflow] Tracking URI: {tracking_uri}")

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log một dict các hyperparameter (một lần ở đầu run).

        Chấp nhận nested dict từ yaml config, sẽ tự flatten thành
        ``section.key`` (ví dụ: ``training.batch_size``).

        Parameters
        ----------
        params : dict
            Dict hyperparameter, có thể là nested (từ yaml config).
        """
        if not self.enabled:
            return
        flat = self._flatten_dict(params)
        # MLflow giới hạn 500 params/run và mỗi value <= 500 ký tự
        mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        lr: Optional[float] = None,
        extra_metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Log metrics sau mỗi epoch.

        Parameters
        ----------
        epoch : int
            Số thứ tự epoch (1-indexed).
        train_loss : float
        val_loss : float
        lr : float, optional
            Learning rate hiện tại (lấy từ optimizer.param_groups[0]['lr']).
        extra_metrics : dict, optional
            Các metric bổ sung (ví dụ: BLEU, accuracy).
        """
        if not self.enabled:
            return

        metrics: Dict[str, float] = {
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        if lr is not None:
            metrics["learning_rate"] = lr
        if extra_metrics:
            metrics.update(extra_metrics)

        mlflow.log_metrics(metrics, step=epoch)

    def log_best_val_loss(self, best_val_loss: float) -> None:
        """Log giá trị val loss tốt nhất khi kết thúc training."""
        if not self.enabled:
            return
        mlflow.log_metric("best_val_loss", best_val_loss)

    def log_artifact(self, local_path: str) -> None:
        """
        Log một file artifact (checkpoint, loss plot, csv log, ...).

        Parameters
        ----------
        local_path : str
            Đường dẫn tuyệt đối hoặc tương đối tới file cần log.
        """
        if not self.enabled:
            return
        if os.path.exists(local_path):
            mlflow.log_artifact(local_path)
        else:
            print(f"[MLflow] Artifact not found, skipping: {local_path}")

    def log_artifacts_dir(self, local_dir: str) -> None:
        """Log toàn bộ một thư mục artifacts."""
        if not self.enabled:
            return
        if os.path.isdir(local_dir):
            mlflow.log_artifacts(local_dir)
        else:
            print(f"[MLflow] Directory not found, skipping: {local_dir}")

    def set_tag(self, key: str, value: Any) -> None:
        """Gán tag tuỳ ý vào run."""
        if not self.enabled:
            return
        mlflow.set_tag(key, str(value))

    def end(self) -> None:
        """Kết thúc MLflow run. Gọi sau khi training hoàn tất."""
        if not self.enabled:
            return
        if mlflow.active_run() is not None:
            mlflow.end_run()
            print("[MLflow] Run finished.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _flatten_dict(
        d: Dict[str, Any], parent_key: str = "", sep: str = "."
    ) -> Dict[str, Any]:
        """Flatten nested dict thành dict phẳng với key ghép bởi sep."""
        items: Dict[str, Any] = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.update(VQATracker._flatten_dict(v, new_key, sep))
            else:
                items[new_key] = v
        return items
