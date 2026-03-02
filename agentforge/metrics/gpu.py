"""
GPU / CUDA metrics collector.

Monitors NVIDIA GPU utilization, VRAM, temperature, and power during
inference benchmarks. Uses pynvml (nvidia-smi Python bindings) and
torch.cuda for real-time hardware metrics.

This module enables AgentForge to benchmark local GPU-accelerated models
alongside cloud API providers, comparing not just accuracy and latency
but also hardware utilization and energy efficiency.

Requires:
    pip install pynvml torch  (only needed for local GPU benchmarks)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("agentforge.metrics.gpu")


@dataclass
class GPUSnapshot:
    """Point-in-time GPU metrics snapshot."""
    timestamp: float
    gpu_utilization_pct: float = 0.0
    memory_used_mb: float = 0.0
    memory_total_mb: float = 0.0
    memory_utilization_pct: float = 0.0
    temperature_c: float = 0.0
    power_draw_w: float = 0.0
    clock_speed_mhz: float = 0.0


@dataclass
class GPUDeviceInfo:
    """Static GPU device information."""
    name: str = "Unknown"
    cuda_version: str = ""
    driver_version: str = ""
    compute_capability: str = ""
    total_memory_mb: float = 0.0
    cuda_cores: int = 0
    available: bool = False


@dataclass
class GPUBenchmarkMetrics:
    """Aggregated GPU metrics from an inference benchmark run."""
    device_info: GPUDeviceInfo = field(default_factory=GPUDeviceInfo)
    snapshots: list[GPUSnapshot] = field(default_factory=list)
    peak_memory_mb: float = 0.0
    avg_gpu_utilization: float = 0.0
    avg_power_draw_w: float = 0.0
    avg_temperature_c: float = 0.0
    total_energy_joules: float = 0.0
    inference_tokens_per_second: float = 0.0

    def to_dict(self) -> dict:
        return {
            "device": {
                "name": self.device_info.name,
                "cuda_version": self.device_info.cuda_version,
                "driver_version": self.device_info.driver_version,
                "compute_capability": self.device_info.compute_capability,
                "total_memory_mb": self.device_info.total_memory_mb,
                "cuda_cores": self.device_info.cuda_cores,
            },
            "performance": {
                "peak_memory_mb": round(self.peak_memory_mb, 1),
                "avg_gpu_utilization_pct": round(self.avg_gpu_utilization, 1),
                "avg_power_draw_w": round(self.avg_power_draw_w, 1),
                "avg_temperature_c": round(self.avg_temperature_c, 1),
                "total_energy_joules": round(self.total_energy_joules, 2),
                "tokens_per_second": round(self.inference_tokens_per_second, 1),
            },
            "num_snapshots": len(self.snapshots),
        }


class GPUMetricsCollector:
    """
    Collects real-time GPU metrics during inference using pynvml.

    Usage:
        collector = GPUMetricsCollector()
        if collector.available:
            collector.start()
            # ... run inference ...
            collector.snapshot()
            metrics = collector.stop()
    """

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._handle = None
        self._nvml_initialized = False
        self._snapshots: list[GPUSnapshot] = []
        self._start_time: float = 0
        self._device_info = GPUDeviceInfo()

        # Try to initialize
        self._init_nvml()

    @property
    def available(self) -> bool:
        """Check if GPU monitoring is available."""
        return self._nvml_initialized

    def _init_nvml(self):
        """Initialize NVIDIA Management Library."""
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_initialized = True

            # Collect static device info
            name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")

            memory_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode("utf-8")

            self._device_info = GPUDeviceInfo(
                name=name,
                driver_version=driver,
                total_memory_mb=memory_info.total / (1024 ** 2),
                available=True,
            )

            # Try to get CUDA info from torch
            try:
                import torch
                if torch.cuda.is_available():
                    cap = torch.cuda.get_device_capability(self.device_index)
                    self._device_info.compute_capability = f"{cap[0]}.{cap[1]}"
                    self._device_info.cuda_version = torch.version.cuda or ""
            except ImportError:
                pass

            logger.info(
                f"GPU monitoring initialized: {self._device_info.name} "
                f"({self._device_info.total_memory_mb:.0f} MB)"
            )

        except ImportError:
            logger.debug("pynvml not installed — GPU monitoring disabled")
        except Exception as e:
            logger.debug(f"GPU monitoring unavailable: {e}")

    def get_device_info(self) -> GPUDeviceInfo:
        """Get static device information."""
        return self._device_info

    def start(self):
        """Start a monitoring session."""
        self._snapshots = []
        self._start_time = time.perf_counter()
        if self.available:
            self.snapshot()  # Initial snapshot

    def snapshot(self) -> GPUSnapshot | None:
        """Take a point-in-time GPU metrics snapshot."""
        if not self.available:
            return None

        try:
            import pynvml

            util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)

            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )
            except Exception:
                temp = 0

            try:
                power = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000  # mW -> W
            except Exception:
                power = 0

            try:
                clock = pynvml.nvmlDeviceGetClockInfo(
                    self._handle, pynvml.NVML_CLOCK_SM
                )
            except Exception:
                clock = 0

            snap = GPUSnapshot(
                timestamp=time.perf_counter() - self._start_time,
                gpu_utilization_pct=util.gpu,
                memory_used_mb=mem.used / (1024 ** 2),
                memory_total_mb=mem.total / (1024 ** 2),
                memory_utilization_pct=util.memory,
                temperature_c=temp,
                power_draw_w=power,
                clock_speed_mhz=clock,
            )

            self._snapshots.append(snap)
            return snap

        except Exception as e:
            logger.warning(f"GPU snapshot failed: {e}")
            return None

    def stop(self, total_tokens: int = 0) -> GPUBenchmarkMetrics:
        """
        Stop monitoring and return aggregated metrics.

        Args:
            total_tokens: Total tokens generated during the benchmark
                         (for tokens/sec calculation).
        """
        if self.available:
            self.snapshot()  # Final snapshot

        elapsed = time.perf_counter() - self._start_time if self._start_time else 0

        metrics = GPUBenchmarkMetrics(
            device_info=self._device_info,
            snapshots=self._snapshots,
        )

        if self._snapshots:
            metrics.peak_memory_mb = max(s.memory_used_mb for s in self._snapshots)
            metrics.avg_gpu_utilization = (
                sum(s.gpu_utilization_pct for s in self._snapshots) / len(self._snapshots)
            )
            metrics.avg_power_draw_w = (
                sum(s.power_draw_w for s in self._snapshots) / len(self._snapshots)
            )
            metrics.avg_temperature_c = (
                sum(s.temperature_c for s in self._snapshots) / len(self._snapshots)
            )

            # Energy = avg power × time
            metrics.total_energy_joules = metrics.avg_power_draw_w * elapsed

        if total_tokens > 0 and elapsed > 0:
            metrics.inference_tokens_per_second = total_tokens / elapsed

        return metrics

    def cleanup(self):
        """Shutdown NVML."""
        if self._nvml_initialized:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass


def get_torch_gpu_info() -> dict:
    """
    Get GPU info via PyTorch's CUDA interface.
    Useful when pynvml isn't available but torch is.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False, "reason": "CUDA not available"}

        device = torch.cuda.current_device()
        return {
            "available": True,
            "device_name": torch.cuda.get_device_name(device),
            "device_count": torch.cuda.device_count(),
            "compute_capability": ".".join(
                str(x) for x in torch.cuda.get_device_capability(device)
            ),
            "cuda_version": torch.version.cuda,
            "memory_allocated_mb": torch.cuda.memory_allocated(device) / (1024 ** 2),
            "memory_reserved_mb": torch.cuda.memory_reserved(device) / (1024 ** 2),
            "max_memory_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        }
    except ImportError:
        return {"available": False, "reason": "torch not installed"}
    except Exception as e:
        return {"available": False, "reason": str(e)}
