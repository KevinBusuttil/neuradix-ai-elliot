"""Bounded subprocess supervision and OS memory observations; no model imports."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

MAX_OUTPUT = 2 * 1024 * 1024


def os_peak_rss():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        scale = 1 if sys.platform == "darwin" else 1024
        return {"bytes": int(value * scale), "method": "resource.RUSAGE_SELF.ru_maxrss",
                "note": "Process lifetime high-water mark including imports, allocator and native tensors."}
    except (ImportError, OSError):
        return {"bytes": None, "method": None, "reason": "OS process high-water API unavailable"}


def current_rss(pid):
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss, "psutil.Process.memory_info.rss"
    except ImportError:
        if sys.platform.startswith("linux"):
            try:
                pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
                return pages * os.sysconf("SC_PAGE_SIZE"), "linux /proc/PID/statm"
            except (OSError, ValueError, IndexError):
                pass
        return None, "unavailable: install evaluation extra (psutil)"
    except (OSError, ProcessLookupError):
        return None, "process unavailable"
    except Exception as error:
        # psutil can race a process exit; preserve unavailability, never a fake 0.
        return None, type(error).__name__


def terminate(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.kill()
    process.wait(timeout=10)


def supervised(command, output_path, timeout=60, interval=0.01):
    """One direct worker, constant sampling state and capped file-backed output."""
    if not math.isfinite(timeout) or timeout <= 0 or not 0.001 <= interval <= 1:
        raise ValueError("invalid supervision limits")
    started, peak, method = time.monotonic(), None, None
    with tempfile.TemporaryFile() as logs:
        process = subprocess.Popen(command, stdout=logs, stderr=logs,
                                   start_new_session=(os.name == "posix"))
        failure = None
        try:
            while process.poll() is None:
                rss, observed = current_rss(process.pid)
                if rss is not None:
                    peak, method = max(peak or 0, rss), observed
                if time.monotonic() - started > timeout:
                    failure = "worker timeout"
                    break
                if os.fstat(logs.fileno()).st_size > MAX_OUTPUT or (
                    output_path.exists() and output_path.stat().st_size > MAX_OUTPUT
                ):
                    failure = "worker output limit exceeded"
                    break
                time.sleep(interval)
            if failure:
                terminate(process)
            if process.returncode != 0 and not failure:
                failure = f"worker exit {process.returncode}"
            if os.fstat(logs.fileno()).st_size > MAX_OUTPUT:
                failure = "worker output limit exceeded"
            if failure:
                logs.seek(0)
                detail = logs.read(2000).decode("utf-8", errors="replace")
                if output_path.exists() and output_path.stat().st_size <= MAX_OUTPUT:
                    try:
                        detail += str(json.loads(output_path.read_text()).get("error", ""))[:2000]
                    except (ValueError, OSError, AttributeError):
                        pass
                raise RuntimeError(f"{failure}: {detail}")
            with output_path.open("rb") as handle:
                raw = handle.read(MAX_OUTPUT + 1)
            if len(raw) > MAX_OUTPUT:
                raise RuntimeError("worker result limit exceeded")
            result = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(result, dict) or result.get("status") != "succeeded":
                raise RuntimeError(f"worker failed: {result.get('error', 'invalid result') if isinstance(result, dict) else 'invalid result'}")
            result["supervision"] = {
                "elapsed_seconds": time.monotonic() - started,
                "sampled_peak_rss_bytes": peak, "rss_method": method,
                "unavailable_reason": None if peak is not None else "No readable process RSS samples",
                "sampling_interval_seconds": interval, "timeout_seconds": timeout,
                "scope": "direct worker process; parent controller and OS file cache excluded",
                "note": "Sampling can miss short peaks; worker OS lifetime high-water is reported separately."}
            return result
        finally:
            terminate(process)


def run_worker(request, timeout=60):
    with tempfile.TemporaryDirectory(prefix="elliot-m1-") as folder:
        directory = Path(folder)
        request_path, result_path = directory / "request.json", directory / "result.json"
        payload = json.dumps(request, allow_nan=False)
        if len(payload.encode()) > 65536:
            raise ValueError("worker request exceeds 64 KiB")
        request_path.write_text(payload)
        return supervised([sys.executable, "-m", "elliot.evaluation.worker",
                           str(request_path), str(result_path)], result_path, timeout)
