"""Registre de metriques Prometheus thread-safe (format texte 0.0.4, sans dependance externe)."""
import threading


class TelemetryRegistry:
    """Compteurs et jauges en memoire pour l'observabilite du service GPU."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests_by_status: dict[int, int] = {}
        self._gpu_oom_total: int = 0
        self._overload_rejections_total: int = 0
        self._inference_count: int = 0
        self._inference_duration_ms_sum: float = 0.0
        self._last_vram_peak_mb: float = 0.0
        self._last_ssim_score: float = 0.0

    def record_status(self, status_code: int) -> None:
        with self._lock:
            self._requests_by_status[status_code] = self._requests_by_status.get(status_code, 0) + 1

    def record_oom(self) -> None:
        with self._lock:
            self._gpu_oom_total += 1
            self._requests_by_status[503] = self._requests_by_status.get(503, 0) + 1

    def record_overload_rejection(self) -> None:
        with self._lock:
            self._overload_rejections_total += 1
            self._requests_by_status[503] = self._requests_by_status.get(503, 0) + 1

    def record_inference(self, duration_ms: float, vram_peak_mb: float, ssim: float) -> None:
        with self._lock:
            self._requests_by_status[200] = self._requests_by_status.get(200, 0) + 1
            self._inference_count += 1
            self._inference_duration_ms_sum += duration_ms
            self._last_vram_peak_mb = vram_peak_mb
            self._last_ssim_score = ssim

    def render_prometheus(self) -> str:
        with self._lock:
            statuses = sorted(self._requests_by_status.items())
            oom_total = self._gpu_oom_total
            overload_total = self._overload_rejections_total
            inf_count = self._inference_count
            inf_sum = self._inference_duration_ms_sum
            vram_peak = self._last_vram_peak_mb
            ssim_score = self._last_ssim_score

        lines = [
            "# HELP upscaler_requests_total Total upscale HTTP requests by status code.",
            "# TYPE upscaler_requests_total counter",
        ]
        for code, count in statuses:
            lines.append(f'upscaler_requests_total{{status="{code}"}} {count}')
        lines.extend(
            [
                "# HELP upscaler_gpu_oom_total Total CUDA out-of-memory errors during inference.",
                "# TYPE upscaler_gpu_oom_total counter",
                f"upscaler_gpu_oom_total {oom_total}",
                "# HELP upscaler_overload_rejections_total Total requests rejected due to bounded admission queue saturation.",
                "# TYPE upscaler_overload_rejections_total counter",
                f"upscaler_overload_rejections_total {overload_total}",
                "# HELP upscaler_inference_duration_ms_sum Cumulative GPU inference time in milliseconds.",
                "# TYPE upscaler_inference_duration_ms_sum counter",
                f"upscaler_inference_duration_ms_sum {inf_sum:.2f}",
                "# HELP upscaler_inference_duration_ms_count Total completed GPU inferences.",
                "# TYPE upscaler_inference_duration_ms_count counter",
                f"upscaler_inference_duration_ms_count {inf_count}",
                "# HELP upscaler_last_vram_peak_mb Last observed peak VRAM usage in MiB.",
                "# TYPE upscaler_last_vram_peak_mb gauge",
                f"upscaler_last_vram_peak_mb {vram_peak:.2f}",
                "# HELP upscaler_last_ssim_score Last computed SSIM quality score.",
                "# TYPE upscaler_last_ssim_score gauge",
                f"upscaler_last_ssim_score {ssim_score:.4f}",
                "",
            ]
        )
        return "\n".join(lines)
