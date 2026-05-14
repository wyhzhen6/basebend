#!/usr/bin/env python3
"""
Generate SIG-style speech datasets from clean audio.

Supported dataset modes:
- triplet: content/style_clean/style/target NST samples
- paired: clean/noisy pairs where clean=content and noisy=target
"""

import argparse
import copy
import hashlib
import json
import logging
import math
import random
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf
import yaml
from pedalboard import GSMFullRateCompressor, Pedalboard, Resample
from tqdm import tqdm

from audio_augmentation import AudioAugmentation
from codec2_distorter import Codec2Distorter
from distorter import Distorter
from synthesizer import audioread, normalize, rms

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

AUDIO_SUFFIXES = (".wav", ".flac")
DATASET_MODE_CHOICES = ("triplet", "paired")


def normalize_dataset_mode(mode: str | None):
    normalized = "triplet" if mode is None else str(mode).strip().lower()
    if normalized not in DATASET_MODE_CHOICES:
        raise ValueError(
            f"Unsupported dataset mode: {mode}. Expected one of {', '.join(DATASET_MODE_CHOICES)}."
        )
    return normalized


def get_dataset_example_label(dataset_mode: str):
    return "pair" if dataset_mode == "paired" else "triplet"


def get_dataset_example_label_plural(dataset_mode: str):
    return "pairs" if dataset_mode == "paired" else "triplets"


def get_dataset_subdirs(dataset_mode: str):
    if dataset_mode == "paired":
        return ("clean", "noisy")
    return ("content", "style_clean", "style", "target")


def build_sample_output_paths(dataset_mode: str, sample_id: str):
    if dataset_mode == "paired":
        return {
            "clean": f"clean/{sample_id}.wav",
            "noisy": f"noisy/{sample_id}.wav",
        }
    return {
        "content": f"content/{sample_id}.wav",
        "style_clean": f"style_clean/{sample_id}.wav",
        "style": f"style/{sample_id}.wav",
        "target": f"target/{sample_id}.wav",
    }


def build_split_config_dirs(split_prefix: str, split_dir: Path, dataset_mode: str):
    if dataset_mode == "paired":
        return {
            f"{split_prefix}_clean_dir": str(split_dir / "clean"),
            f"{split_prefix}_noisy_dir": str(split_dir / "noisy"),
        }
    return {
        f"{split_prefix}_content_dir": str(split_dir / "content"),
        f"{split_prefix}_style_clean_dir": str(split_dir / "style_clean"),
        f"{split_prefix}_style_dir": str(split_dir / "style"),
        f"{split_prefix}_target_dir": str(split_dir / "target"),
    }


def build_pure_noise_sample_id(split_name: str, sample_idx: int):
    split_token = str(split_name).strip().lower().replace(" ", "_")
    return f"{split_token}_pure_noise_{int(sample_idx):06d}"


def split_count_by_weights(total_count: int, primary_weight: int, secondary_weight: int):
    total_count = max(0, int(total_count))
    primary_weight = max(0, int(primary_weight))
    secondary_weight = max(0, int(secondary_weight))
    if total_count <= 0:
        return 0, 0
    total_weight = primary_weight + secondary_weight
    if total_weight <= 0:
        return total_count, 0
    secondary_count = (total_count * secondary_weight) // total_weight
    primary_count = total_count - secondary_count
    return primary_count, secondary_count


def format_pct(numerator: int, denominator: int | None):
    if denominator is None or denominator <= 0:
        return "n/a"
    return f"{100.0 * float(numerator) / float(denominator):.2f}%"


def format_elapsed(seconds: float):
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class ProgressLogWriter:
    """Append periodic progress snapshots to a plain-text log file."""

    def __init__(self, log_path: Path, interval_sec: float, sample_label_plural: str = "triplets"):
        self.log_path = Path(log_path)
        self.interval_sec = float(interval_sec)
        self.sample_label_plural = str(sample_label_plural)
        self.start_time = time.time()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = "running"
        self._current_split: str | None = None
        self._splits: dict[str, dict[str, Any]] = {}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("")
        with self._lock:
            self._append_snapshot_locked(reason="started")
        self._thread = threading.Thread(target=self._run, name="progress-log-writer", daemon=True)
        self._thread.start()

    def register_split(self, split_name: str, total_source_files: int, target_triplets: int | None):
        with self._lock:
            split_state = self._splits.setdefault(
                split_name,
                {
                    "status": "pending",
                    "completed_source_files": 0,
                    "total_source_files": 0,
                    "generated_triplets": 0,
                    "target_triplets": None,
                    "note": "",
                },
            )
            split_state["total_source_files"] = max(0, int(total_source_files))
            split_state["target_triplets"] = None if target_triplets is None else max(0, int(target_triplets))

    def mark_split_started(self, split_name: str):
        with self._lock:
            split_state = self._splits.setdefault(split_name, {})
            split_state["status"] = "running"
            split_state["note"] = ""
            self._current_split = split_name
            self._append_snapshot_locked(reason=f"{split_name.lower()} started")

    def update_split(self, split_name: str, completed_source_files_delta: int, generated_triplets_delta: int):
        with self._lock:
            split_state = self._splits.setdefault(
                split_name,
                {
                    "status": "running",
                    "completed_source_files": 0,
                    "total_source_files": 0,
                    "generated_triplets": 0,
                    "target_triplets": None,
                    "note": "",
                },
            )
            split_state["completed_source_files"] += int(completed_source_files_delta)
            split_state["generated_triplets"] += int(generated_triplets_delta)

    def add_split_target(self, split_name: str, target_triplets_delta: int):
        with self._lock:
            split_state = self._splits.setdefault(
                split_name,
                {
                    "status": "running",
                    "completed_source_files": 0,
                    "total_source_files": 0,
                    "generated_triplets": 0,
                    "target_triplets": 0,
                    "note": "",
                },
            )
            current_target = split_state.get("target_triplets")
            if current_target is None:
                current_target = 0
            split_state["target_triplets"] = max(0, int(current_target) + int(target_triplets_delta))

    def mark_split_finished(self, split_name: str):
        with self._lock:
            split_state = self._splits.setdefault(split_name, {})
            split_state["status"] = "done"
            split_state["note"] = ""
            if self._current_split == split_name:
                self._current_split = None
            self._append_snapshot_locked(reason=f"{split_name.lower()} finished")

    def mark_split_skipped(self, split_name: str, note: str):
        with self._lock:
            split_state = self._splits.setdefault(
                split_name,
                {
                    "completed_source_files": 0,
                    "total_source_files": 0,
                    "generated_triplets": 0,
                    "target_triplets": 0,
                    "note": "",
                },
            )
            split_state["status"] = "skipped"
            split_state["note"] = note
            if self._current_split == split_name:
                self._current_split = None
            self._append_snapshot_locked(reason=f"{split_name.lower()} skipped")

    def mark_done(self):
        with self._lock:
            self._status = "done"
            self._current_split = None
            self._append_snapshot_locked(reason="completed")

    def mark_failed(self, exc: Exception):
        with self._lock:
            self._status = f"failed: {exc}"
            self._append_snapshot_locked(reason="failed")

    def close(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_sec + 1.0))

    def _run(self):
        while not self._stop_event.wait(self.interval_sec):
            with self._lock:
                self._append_snapshot_locked(reason="interval")

    def _append_snapshot_locked(self, reason: str):
        now = time.time()
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        sample_label_plural_key = self.sample_label_plural.replace(" ", "_")
        overall_completed_files = 0
        overall_total_files = 0
        overall_generated_triplets = 0
        overall_target_triplets = 0
        all_targets_known = True

        split_names = list(self._splits.keys())
        for split_name in split_names:
            split_state = self._splits[split_name]
            overall_completed_files += int(split_state.get("completed_source_files", 0))
            overall_total_files += int(split_state.get("total_source_files", 0))
            overall_generated_triplets += int(split_state.get("generated_triplets", 0))
            target_triplets = split_state.get("target_triplets")
            if target_triplets is None:
                all_targets_known = False
            else:
                overall_target_triplets += int(target_triplets)

        lines = [
            "=" * 72,
            f"timestamp: {timestamp}",
            f"reason: {reason}",
            f"status: {self._status}",
            f"elapsed: {format_elapsed(now - self.start_time)}",
            f"current_split: {self._current_split or 'none'}",
            "",
            (
                "overall_source_files: "
                f"{overall_completed_files}/{overall_total_files} "
                f"({format_pct(overall_completed_files, overall_total_files)})"
            ),
        ]

        if all_targets_known and overall_total_files > 0:
            lines.append(
                f"overall_{sample_label_plural_key}: "
                f"{overall_generated_triplets}/{overall_target_triplets} "
                f"({format_pct(overall_generated_triplets, overall_target_triplets)})"
            )
        else:
            lines.append(f"overall_{sample_label_plural_key}_generated: {overall_generated_triplets}")

        for split_name in split_names:
            split_state = self._splits[split_name]
            completed_files = int(split_state.get("completed_source_files", 0))
            total_files = int(split_state.get("total_source_files", 0))
            generated_triplets = int(split_state.get("generated_triplets", 0))
            target_triplets = split_state.get("target_triplets")
            lines.extend(
                [
                    "",
                    f"[{split_name}]",
                    f"status: {split_state.get('status', 'pending')}",
                    (
                        "source_files: "
                        f"{completed_files}/{total_files} "
                        f"({format_pct(completed_files, total_files)})"
                    ),
                ]
            )
            if target_triplets is None:
                lines.append(f"{sample_label_plural_key}_generated: {generated_triplets}")
            else:
                lines.append(
                    f"{sample_label_plural_key}: "
                    f"{generated_triplets}/{int(target_triplets)} "
                    f"({format_pct(generated_triplets, int(target_triplets))})"
                )
            note = str(split_state.get("note", "")).strip()
            if note:
                lines.append(f"note: {note}")

        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
            handle.write("\n")


def walk_audio_files(root: Path):
    """Find matching audio files only in the top level of a directory."""
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
            yield path


def collect_audio_files(directories: list[Path]):
    paths: list[Path] = []
    for directory in directories:
        paths.extend(sorted(walk_audio_files(directory)))
    return paths


def load_and_resample(path: Path, target_sr: int):
    """Load audio, resample to target_sr, and return mono float32."""
    wav, _ = audioread(str(path), sr=target_sr, dtype=np.float32)
    return np.asarray(wav, dtype=np.float32)


def make_stable_seed(base_seed: int, *parts):
    """Build a stable 32-bit seed from a base seed and arbitrary identifiers."""
    payload = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:8], "little")) % (2**32 - 1)


def chunk_start_positions(
    num_samples: int,
    chunk_samples: int,
    stride_samples: int | None = None,
    min_tail_samples: int = 0,
):
    """Return chunk start positions.

    Defaults produce the original non-overlapping behavior when `stride_samples` is
    None (stride == chunk_samples) and `min_tail_samples == 0` (keep any tail).
    If `min_tail_samples` > 0, the final short tail is dropped when its length is
    smaller than `min_tail_samples`.
    """
    if num_samples <= 0:
        return [0]
    if stride_samples is None:
        stride = int(chunk_samples)
    else:
        stride = int(max(1, stride_samples))

    starts = list(range(0, max(1, num_samples), stride))
    # If the last start would produce a tail shorter than min_tail_samples, drop it.
    if starts:
        last_start = starts[-1]
        tail_len = max(0, num_samples - last_start)
        if tail_len < int(min_tail_samples):
            starts = starts[:-1]
    return starts


def count_chunks_for_path(
    path: Path, target_sr: int, chunk_samples: int, stride_samples: int | None = None, min_tail_samples: int = 0
):
    """Count how many chunks a source file will produce after resampling."""
    wav = load_and_resample(path, target_sr)
    return len(chunk_start_positions(len(wav), chunk_samples, stride_samples=stride_samples, min_tail_samples=min_tail_samples))


def plan_limited_content_paths(
    content_paths: list[Path],
    target_sr: int,
    chunk_samples: int,
    max_samples: int | None,
    stride_samples: int | None = None,
    min_tail_samples: int = 0,
):
    """
    Limit the content-path list to a deterministic prefix that fits within a sample budget.

    Returns a list of `(path, max_chunks_for_path)` pairs plus the planned total triplet count.
    """
    if max_samples is None:
        return [(path, None) for path in content_paths], None
    if max_samples <= 0:
        return [], 0

    remaining = max_samples
    planned: list[tuple[Path, int]] = []
    planned_total = 0

    for content_path in content_paths:
        if remaining <= 0:
            break
        num_chunks = count_chunks_for_path(content_path, target_sr, chunk_samples, stride_samples=stride_samples, min_tail_samples=min_tail_samples)
        if num_chunks <= 0:
            continue
        allowed_chunks = min(num_chunks, remaining)
        planned.append((content_path, allowed_chunks))
        planned_total += allowed_chunks
        remaining -= allowed_chunks

    return planned, planned_total


def extract_chunk(wav: np.ndarray, start: int, chunk_samples: int, pad: bool = True):
    """Extract a chunk starting at `start` with nominal length `chunk_samples`.

    By default this will zero-pad the tail to `chunk_samples` to preserve fixed-length
    behavior. If `pad` is False, the returned chunk will be the actual available
    samples (no zero-padding) and may be shorter than `chunk_samples`.
    """
    chunk = wav[start : start + chunk_samples]
    valid_samples = len(chunk)
    if valid_samples < chunk_samples and pad:
        chunk = np.pad(chunk, (0, chunk_samples - valid_samples))
    return chunk.astype(np.float32), valid_samples


def gcc_phat_align(clean: np.ndarray, noisy: np.ndarray, max_shift: int = None):
    clean = np.asarray(clean, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)
    n = len(clean) + len(noisy) - 1
    N = 1 << (n - 1).bit_length()
    CLEAN_FFT = np.fft.rfft(clean, n=N)
    NOISY_FFT = np.fft.rfft(noisy, n=N)
    R = NOISY_FFT * np.conj(CLEAN_FFT)
    mag = np.abs(R)
    mag[mag == 0] = 1e-8
    cc = np.fft.irfft(R / mag, n=N)
    
    if max_shift is None:
        max_shift = N // 2
        
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift]))
    shift = np.argmax(np.abs(cc)) - max_shift
    logger.debug("GCC-PHAT alignment: detected shift = %d samples (%.3f ms at the given sr)", shift, shift / 1e3)
    
    if shift > 0:
        aligned_noisy = np.pad(noisy[shift:], (0, shift))
        aligned_clean = clean
        logger.debug("GCC-PHAT: noisy advanced by %d samples (noisy was lagging)", shift)
    elif shift < 0:
        aligned_clean = np.pad(clean[-shift:], (0, -shift))
        aligned_noisy = noisy
        logger.debug("GCC-PHAT: clean advanced by %d samples (clean was lagging)", -shift)
    else:
        aligned_clean = clean
        aligned_noisy = noisy
        logger.debug("GCC-PHAT: no alignment needed (shift = 0)")
        
    return aligned_clean.astype(np.float32), aligned_noisy.astype(np.float32)


def crop_rttm_for_chunk(source_rttm_path: Path, dest_rttm_path: Path, chunk_start_sec: float, chunk_duration_sec: float, file_id: str):
    if not source_rttm_path.exists():
        logger.warning("RTTM crop: source file not found: %s", source_rttm_path)
        return
    lines = []
    skipped = 0
    with open(source_rttm_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 8 and parts[0] == "SPEAKER":
                try:
                    start = float(parts[3])
                    duration = float(parts[4])
                    end = start + duration
                    
                    chunk_end_sec = chunk_start_sec + chunk_duration_sec
                    if start < chunk_end_sec and end > chunk_start_sec:
                        new_start = max(0.0, start - chunk_start_sec)
                        new_end = min(chunk_duration_sec, end - chunk_start_sec)
                        new_duration = new_end - new_start
                        if new_duration > 0.001:
                            parts[1] = file_id
                            parts[3] = f"{new_start:.3f}"
                            parts[4] = f"{new_duration:.3f}"
                            lines.append(" ".join(parts))
                        else:
                            skipped += 1
                    else:
                        skipped += 1
                except ValueError:
                    continue
    logger.info(
        "RTTM crop [%s]: chunk=[%.3f, %.3f)s, kept %d segment(s), skipped %d out-of-range.",
        file_id, chunk_start_sec, chunk_start_sec + chunk_duration_sec, len(lines), skipped,
    )
    if lines:
        dest_rttm_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_rttm_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        logger.info("RTTM crop [%s]: written to %s", file_id, dest_rttm_path)
    else:
        logger.warning("RTTM crop [%s]: no valid segments in chunk window; output file NOT written.", file_id)


def load_cached_audio(path: Path, target_sr: int, cache: dict[Path, np.ndarray]):
    """Load audio once per worker and reuse it across chunk assembly."""
    cached = cache.get(path)
    if cached is None:
        cached = load_and_resample(path, target_sr)
        cache[path] = cached
    return cached


def assemble_chunk_from_file_sequence(
    start_path: Path,
    start_sample: int,
    ordered_paths: list[Path],
    target_sr: int,
    chunk_samples: int,
    cache: dict[Path, np.ndarray],
):
    """
    Assemble a fixed-length chunk, continuing into later files when the first file is too short.

    Each file is used at most once in the provided order. If the full sequence is still too short,
    the remainder is zero-padded as a final fallback.
    """
    if not ordered_paths:
        raise ValueError("ordered_paths must not be empty")

    path_to_index = {path: idx for idx, path in enumerate(ordered_paths)}
    if start_path not in path_to_index:
        raise ValueError(f"start_path {start_path} is not present in ordered_paths")

    pieces = []
    components = []
    remaining = int(chunk_samples)
    start_index = path_to_index[start_path]

    for relative_idx in range(len(ordered_paths)):
        path = ordered_paths[(start_index + relative_idx) % len(ordered_paths)]
        wav = load_cached_audio(path, target_sr, cache)
        piece_start = start_sample if relative_idx == 0 else 0
        if piece_start >= len(wav):
            continue
        piece = wav[piece_start: piece_start + remaining]
        if len(piece) == 0:
            continue
        pieces.append(piece.astype(np.float32, copy=False))
        components.append(
            {
                "path": str(path),
                "start_sample": int(piece_start),
                "num_samples": int(len(piece)),
            }
        )
        remaining -= len(piece)
        if remaining <= 0:
            break

    if pieces:
        chunk = np.concatenate(pieces).astype(np.float32, copy=False)
    else:
        chunk = np.zeros(0, dtype=np.float32)

    valid_samples = len(chunk)
    if valid_samples < chunk_samples:
        chunk = np.pad(chunk, (0, chunk_samples - valid_samples))
    return chunk.astype(np.float32), valid_samples, components


def load_random_chunk(path: Path, target_sr: int, chunk_samples: int):
    """Load a waveform and sample a random fixed-length chunk from it."""
    wav = load_and_resample(path, target_sr)
    if len(wav) <= chunk_samples:
        chunk, valid_samples = extract_chunk(wav, 0, chunk_samples)
        return chunk, 0, valid_samples

    start = random.randint(0, len(wav) - chunk_samples)
    chunk = wav[start:start + chunk_samples]
    return chunk.astype(np.float32), start, chunk_samples


def build_sample_id(content_path: Path, chunk_idx: int):
    """Build a stable output id that avoids collisions across source directories."""
    digest = hashlib.sha1(str(content_path).encode("utf-8")).hexdigest()[:10]
    return f"{content_path.stem}_{digest}_chunk{chunk_idx:04d}"


def save_generated_sample(
    output_dir: Path,
    sample_id: str,
    dataset_mode: str,
    content_wav,
    target_wav,
    sr: int,
    style_clean_wav=None,
    style_wav=None,
):
    """Write one generated sample to disk in the requested dataset layout."""
    # Leave a little PCM headroom instead of writing full-scale samples right at +/-1.0.
    content_wav = np.clip(np.asarray(content_wav, dtype=np.float32), -0.99, 0.99)
    target_wav = np.clip(np.asarray(target_wav, dtype=np.float32), -0.99, 0.99)

    if dataset_mode == "paired":
        sf.write(str(output_dir / "clean" / f"{sample_id}.wav"), content_wav, sr, subtype="PCM_16")
        sf.write(str(output_dir / "noisy" / f"{sample_id}.wav"), target_wav, sr, subtype="PCM_16")
        return

    if style_clean_wav is None or style_wav is None:
        raise ValueError("Triplet mode requires style_clean_wav and style_wav")

    style_clean_wav = np.clip(np.asarray(style_clean_wav, dtype=np.float32), -0.99, 0.99)
    style_wav = np.clip(np.asarray(style_wav, dtype=np.float32), -0.99, 0.99)
    sf.write(str(output_dir / "content" / f"{sample_id}.wav"), content_wav, sr, subtype="PCM_16")
    sf.write(str(output_dir / "style_clean" / f"{sample_id}.wav"), style_clean_wav, sr, subtype="PCM_16")
    sf.write(str(output_dir / "style" / f"{sample_id}.wav"), style_wav, sr, subtype="PCM_16")
    sf.write(str(output_dir / "target" / f"{sample_id}.wav"), target_wav, sr, subtype="PCM_16")


def validate_style_pool(split_name: str, paths: list[Path]):
    """Require at least two clean files so style can never fall back to content."""
    if len(paths) < 2:
        raise ValueError(
            f"{split_name} split needs at least 2 clean files so style is never sampled "
            f"from the same source as content; got {len(paths)}."
        )


def sanitize_for_json(value: Any):
    """Convert nested objects into JSON-friendly Python primitives."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: sanitize_for_json(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(val) for val in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_runtime_overrides(args, sig_cfg: dict[str, Any]):
    return {
        "DATASET_MODE": args.dataset_mode,
        "PURE_NOISE_SAMPLES": args.pure_noise_samples,
        "BG_PROB": sig_cfg.get("onlinesynth_nearend_prop_noisy"),
        "RIR_PROB": args.rir_prob,
        "BG_WEIGHT_DIR": None if args.bg_weight_dir is None else str(args.bg_weight_dir),
        "BG_WEIGHT_PROB": args.bg_weight_prob,
        "MAX_SAMPLES": args.max_samples,
    }


def _coerce_path_list(value: Any):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [Path(item) for item in value]
    return [Path(value)]


def apply_datagen_runtime_defaults(args, sig_cfg: dict[str, Any]):
    runtime_cfg = sig_cfg.get("datagen_runtime", {}) or {}

    if args.fg_dir is None and runtime_cfg.get("fg_dir") is not None:
        args.fg_dir = _coerce_path_list(runtime_cfg.get("fg_dir"))
    if args.bg_dir is None:
        args.bg_dir = _coerce_path_list(runtime_cfg.get("bg_dir")) or []
    if args.rir_dir is None:
        args.rir_dir = _coerce_path_list(runtime_cfg.get("rir_dir")) or []
    if args.rttm_dir is None and runtime_cfg.get("rttm_dir") is not None:
        args.rttm_dir = Path(runtime_cfg["rttm_dir"])
    if args.output_dir is None and runtime_cfg.get("output_dir") is not None:
        args.output_dir = Path(runtime_cfg["output_dir"])
    if args.dataset_mode is None and runtime_cfg.get("dataset_mode") is not None:
        args.dataset_mode = normalize_dataset_mode(runtime_cfg.get("dataset_mode"))
    if args.pure_noise_samples is None and runtime_cfg.get("pure_noise_samples") is not None:
        args.pure_noise_samples = int(runtime_cfg["pure_noise_samples"])

    if args.sr is None:
        args.sr = int(runtime_cfg.get("sr", 24000))
    if args.chunk_sec is None:
        args.chunk_sec = float(runtime_cfg.get("chunk_sec", 5.0))
    if args.stride_sec is None:
        args.stride_sec = float(runtime_cfg.get("stride_sec", args.chunk_sec))
    if args.min_tail_sec is None:
        args.min_tail_sec = float(runtime_cfg.get("min_tail_sec", 0.0))
    if "preserve_files" in runtime_cfg:
        args.preserve_files = bool(runtime_cfg["preserve_files"])
    if "no_pad" in runtime_cfg:
        args.no_pad = bool(runtime_cfg["no_pad"])
    if args.val_num is None:
        args.val_num = int(runtime_cfg.get("val_num", 100))
    if args.nj is None:
        args.nj = int(runtime_cfg.get("nj", 1))
    if args.seed is None:
        args.seed = int(runtime_cfg.get("seed", 42))

    if args.bg_prob is None and runtime_cfg.get("bg_prob") is not None:
        args.bg_prob = float(runtime_cfg["bg_prob"])
    if args.rir_prob is None and runtime_cfg.get("rir_prob") is not None:
        args.rir_prob = float(runtime_cfg["rir_prob"])
    if args.bg_weight_dir is None and runtime_cfg.get("bg_weight_dir"):
        args.bg_weight_dir = Path(runtime_cfg["bg_weight_dir"])
    if args.bg_weight_prob is None and runtime_cfg.get("bg_weight_prob") is not None:
        args.bg_weight_prob = float(runtime_cfg["bg_weight_prob"])
    if args.max_samples is None and runtime_cfg.get("max_samples") is not None:
        args.max_samples = int(runtime_cfg["max_samples"])

    if args.rir_prob is None:
        args.rir_prob = 0.5
    if args.bg_weight_prob is None:
        args.bg_weight_prob = 0.0
    if args.pure_noise_samples is None:
        args.pure_noise_samples = 0
    args.dataset_mode = normalize_dataset_mode(args.dataset_mode)

    return args


def build_used_config_payload(args, sig_cfg: dict[str, Any], chunk_samples: int):
    return sanitize_for_json(
        {
            "sig_config_source": str(args.sig_config),
            "runtime_overrides": build_runtime_overrides(args, sig_cfg),
            "generation": {
                "output_dir": str(args.output_dir),
                "dataset_mode": args.dataset_mode,
                "pure_noise_samples": args.pure_noise_samples,
                "fg_dirs": [str(directory) for directory in args.fg_dir],
                "bg_dirs": [str(directory) for directory in args.bg_dir],
                "rir_dirs": [str(directory) for directory in args.rir_dir],
                "sr": args.sr,
                "chunk_sec": args.chunk_sec,
                "chunk_num_samples": chunk_samples,
                "preserve_files": bool(getattr(args, "preserve_files", False)),
                "no_pad": bool(getattr(args, "no_pad", False)),
                "stride_sec": getattr(args, "stride_sec", None),
                "min_tail_sec": getattr(args, "min_tail_sec", 0.0),
                "val_num": args.val_num,
                "max_samples": args.max_samples,
                "test_mode": args.test_mode,
                "nj": args.nj,
                "seed": args.seed,
            },
            "sig_config": copy.deepcopy(sig_cfg),
        }
    )


def write_used_config(output_path: Path, payload: dict[str, Any]):
    with open(output_path, "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)


def build_distorter_params(
    sig_cfg: dict[str, Any],
    rir_paths: list[Path],
    rir_likelihood: float,
):
    params = copy.deepcopy(sig_cfg["onlinesynth_mic_distortions"]["distortion_types"]["param_ranges"])
    params.pop("mic_bandpass", None)
    if rir_paths:
        params["room_mic_impulse_response_file"] = {
            "range": [str(path) for path in rir_paths],
            "likelihood": rir_likelihood,
        }
    return params


def sample_gain_recipe(sig_cfg: dict[str, Any], chunk_samples: int):
    prob = float(sig_cfg.get("onlinesynth_nearend_apply_gain_change", 0.0))
    if chunk_samples <= 0 or random.random() >= prob:
        return None

    gain_db = float(random.uniform(-18.0, 18.0))
    start_max = max(0, chunk_samples - (chunk_samples // 5))
    start_sample = random.randint(0, start_max) if start_max > 0 else 0
    end_sample = None
    if random.random() < 0.5 and start_sample < chunk_samples:
        end_sample = random.randint(start_sample, chunk_samples - 1)

    return {
        "gain_db": gain_db,
        "start_sample": start_sample,
        "end_sample": end_sample,
    }


def build_pre_agc(sig_cfg: dict[str, Any]):
    pre_agc_cfg = sig_cfg.get("onlinesynth_pre_agc")
    if pre_agc_cfg is None:
        return None
    return AudioAugmentation(pre_agc_cfg)


def build_codec2_distorter(sig_cfg: dict[str, Any]):
    codec2_cfg = sig_cfg.get("onlinesynth_codec2")
    if not codec2_cfg or not codec2_cfg.get("enabled", False):
        return None
    return Codec2Distorter(codec2_cfg)


def sample_pre_agc_recipe(
    pre_agc: AudioAugmentation | None,
    reference_chunk: np.ndarray,
    sr: int,
):
    if pre_agc is None:
        return {"mode": "none"}
    return pre_agc.sample_recipe(reference_chunk, sr)


def sample_codec2_recipe(codec2_distorter: Codec2Distorter | None):
    if codec2_distorter is None:
        return None
    return codec2_distorter.sample_recipe()


def sample_bandpass_recipe(sig_cfg: dict[str, Any], sr: int):
    bandpass_cfg = (
        sig_cfg.get("onlinesynth_mic_distortions", {})
        .get("distortion_types", {})
        .get("param_ranges", {})
        .get("mic_bandpass")
    )
    if not bandpass_cfg:
        return None
    if random.random() >= float(bandpass_cfg.get("likelihood", 0.0)):
        return None

    nyquist = 0.5 * sr
    high_freq = min(float(random.uniform(*bandpass_cfg["high_freq"])), nyquist * 0.95)
    low_freq = min(float(random.uniform(*bandpass_cfg["low_freq"])), high_freq * 0.8)
    if low_freq <= 0 or high_freq <= low_freq:
        return None

    return {
        "low_freq": low_freq,
        "high_freq": high_freq,
        "order": int(bandpass_cfg["order"]),
    }


def sample_output_clipping_recipe(sig_cfg: dict[str, Any]):
    clip_cfg = sig_cfg.get("onlinesynth_output_clipping")
    if not clip_cfg or not clip_cfg.get("enabled", False):
        return None
    if random.random() >= float(clip_cfg.get("likelihood", 1.0)):
        return None

    threshold_cfg = clip_cfg.get("threshold", 1.0)
    if isinstance(threshold_cfg, (list, tuple)):
        threshold = float(random.uniform(float(threshold_cfg[0]), float(threshold_cfg[1])))
    else:
        threshold = float(threshold_cfg)
    threshold = min(max(threshold, 1e-4), 1.0)
    return {"threshold": threshold}


def path_is_within_directory(path: Path, directory: Path | None):
    """Return whether path belongs to the provided directory tree."""
    if directory is None:
        return False
    try:
        resolved_path = path.resolve()
        resolved_dir = directory.resolve()
    except FileNotFoundError:
        resolved_path = path.absolute()
        resolved_dir = directory.absolute()
    return resolved_path == resolved_dir or resolved_dir in resolved_path.parents


def choose_weighted_bg_path(
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    bg_weight_prob: float,
):
    """Sample a noise file with an exact preferred-directory share when possible."""
    if not bg_paths:
        raise ValueError("bg_paths must not be empty")

    if bg_weight_prob <= 0.0 or not preferred_bg_paths:
        return random.choice(bg_paths)
    if not non_preferred_bg_paths:
        return random.choice(preferred_bg_paths)

    if random.random() < bg_weight_prob:
        return random.choice(preferred_bg_paths)
    return random.choice(non_preferred_bg_paths)


def sample_noise_recipe(
    sig_cfg: dict[str, Any],
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    chunk_samples: int,
    bg_weight_prob: float = 0.0,
):
    prob = float(sig_cfg.get("onlinesynth_nearend_prop_noisy", 0.0))
    if not bg_paths or random.random() >= prob:
        return None

    snr_interval = sig_cfg.get("onlinesynth_nearend_snr_interval", [-10, 20])
    recipe = {
        "noise_path": str(
            choose_weighted_bg_path(bg_paths, preferred_bg_paths, non_preferred_bg_paths, bg_weight_prob)
        ),
        "crop_seed": int(np.random.randint(0, 2**31 - 1)),
        "snr_db": float(random.uniform(min(snr_interval), max(snr_interval))),
        "apply_after_processing": (
            random.random() < float(sig_cfg.get("onlinesynth_nearend_prop_late_noise", 0.0))
        ),
    }
    gaussian_prob = float(sig_cfg.get("onlinesynth_nearend_prop_add_gaussian_ne_noise", 0.0))
    if random.random() < gaussian_prob:
        gaussian_length_ratio_cfg = sig_cfg.get("onlinesynth_nearend_gaussian_length_ratio_interval")
        if gaussian_length_ratio_cfg is None:
            gaussian_ratio = 1.0
        elif isinstance(gaussian_length_ratio_cfg, (int, float)):
            gaussian_ratio = float(gaussian_length_ratio_cfg)
        elif isinstance(gaussian_length_ratio_cfg, (list, tuple)) and len(gaussian_length_ratio_cfg) == 2:
            gaussian_min = float(gaussian_length_ratio_cfg[0])
            gaussian_max = float(gaussian_length_ratio_cfg[1])
            if gaussian_min > gaussian_max:
                gaussian_min, gaussian_max = gaussian_max, gaussian_min
            gaussian_ratio = float(random.uniform(gaussian_min, gaussian_max))
        else:
            raise ValueError(
                "onlinesynth_nearend_gaussian_length_ratio_interval must be a number or a 2-item list/tuple"
            )

        gaussian_ratio = min(max(gaussian_ratio, 0.0), 1.0)
        gaussian_num_samples = int(round(chunk_samples * gaussian_ratio))
        if gaussian_ratio > 0.0 and gaussian_num_samples == 0:
            gaussian_num_samples = 1
        gaussian_num_samples = min(max(gaussian_num_samples, 0), int(chunk_samples))
        gaussian_start_sample = 0
        if 0 < gaussian_num_samples < chunk_samples:
            gaussian_start_sample = random.randint(0, chunk_samples - gaussian_num_samples)

        recipe["gaussian_seed"] = int(np.random.randint(0, 2**31 - 1))
        recipe["gaussian_db_reduction"] = float(random.random() * 10.0)
        recipe["gaussian_length_ratio"] = gaussian_ratio
        recipe["gaussian_start_sample"] = int(gaussian_start_sample)
        recipe["gaussian_num_samples"] = int(gaussian_num_samples)
    return recipe


def sample_pure_noise_recipe(
    sig_cfg: dict[str, Any],
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    chunk_samples: int,
    bg_weight_prob: float = 0.0,
):
    if not bg_paths:
        raise ValueError("Pure noise samples require at least one background-noise file.")

    forced_noise_cfg = copy.deepcopy(sig_cfg)
    forced_noise_cfg["onlinesynth_nearend_prop_noisy"] = 1.0
    recipe = sample_noise_recipe(
        forced_noise_cfg,
        bg_paths,
        preferred_bg_paths,
        non_preferred_bg_paths,
        chunk_samples,
        bg_weight_prob,
    )
    if recipe is None:
        raise RuntimeError("Failed to sample a pure-noise recipe even though background-noise files are available.")
    return recipe


def sample_sig_recipe(
    distorter: Distorter,
    pre_agc: AudioAugmentation | None,
    codec2_distorter: Codec2Distorter | None,
    sig_cfg: dict[str, Any],
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    bg_weight_prob: float,
    reference_chunk: np.ndarray,
    chunk_samples: int,
    sr: int,
):
    return {
        "pre_agc": sample_pre_agc_recipe(pre_agc, reference_chunk, sr),
        "nearend_gain": sample_gain_recipe(sig_cfg, chunk_samples),
        "nearend_noise": sample_noise_recipe(
            sig_cfg,
            bg_paths,
            preferred_bg_paths,
            non_preferred_bg_paths,
            chunk_samples,
            bg_weight_prob,
        ),
        "nearend_normalize_level": sig_cfg.get("onlinesynth_nearend_normalize_volume", None),
        "mic_bandpass": sample_bandpass_recipe(sig_cfg, sr),
        "mic_distorter_params": distorter.generate_random_params(),
        "codec2": sample_codec2_recipe(codec2_distorter),
        "output_clipping": sample_output_clipping_recipe(sig_cfg),
    }


def apply_gain_recipe(audio: np.ndarray, recipe: dict[str, Any] | None):
    if recipe is None:
        return audio.astype(np.float32, copy=True)

    output = audio.astype(np.float32, copy=True)
    scale = 10 ** (float(recipe["gain_db"]) / 20.0)
    start_sample = max(0, min(int(recipe["start_sample"]), len(output)))
    end_sample = recipe.get("end_sample", None)
    if end_sample is None:
        end_sample = len(output)
    else:
        end_sample = max(0, min(int(end_sample), len(output)))
    output[start_sample:end_sample] *= scale
    return output.astype(np.float32)


def apply_output_clipping(audio: np.ndarray, recipe: dict[str, Any] | None):
    if recipe is None:
        return np.asarray(audio, dtype=np.float32)
    threshold = float(recipe.get("threshold", 1.0))
    threshold = min(max(threshold, 1e-4), 1.0)
    return np.clip(np.asarray(audio, dtype=np.float32), -threshold, threshold).astype(np.float32)


def apply_bandwidth_filter(
    audio: np.ndarray,
    sr: int,
    lowcut: float | None = None,
    highcut: float | None = None,
    order: int = 5,
    prototype: str = "butter",
    ripple_db: float = 0.2,
    stopband_db: float = 80.0,
):
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) == 0 or (lowcut is None and highcut is None):
        return audio

    nyquist = 0.5 * sr
    lowcut_hz = None if lowcut is None else max(1.0, float(lowcut))
    highcut_hz = None if highcut is None else min(float(highcut), nyquist * 0.95)

    if lowcut_hz is not None and lowcut_hz >= nyquist:
        return audio
    if highcut_hz is not None and highcut_hz <= 0.0:
        return audio
    if lowcut_hz is not None and highcut_hz is not None and lowcut_hz >= highcut_hz:
        return audio

    if lowcut_hz is not None and highcut_hz is not None:
        critical = [lowcut_hz / nyquist, highcut_hz / nyquist]
        btype = "bandpass"
    elif lowcut_hz is not None:
        critical = lowcut_hz / nyquist
        btype = "highpass"
    else:
        critical = highcut_hz / nyquist
        btype = "lowpass"

    if prototype == "ellip":
        sos = scipy.signal.ellip(
            int(order),
            float(ripple_db),
            float(stopband_db),
            critical,
            analog=False,
            btype=btype,
            output="sos",
        )
    else:
        sos = scipy.signal.butter(int(order), critical, analog=False, btype=btype, output="sos")
    filtered = scipy.signal.sosfilt(sos.astype(np.float32), audio)
    if np.all(np.isfinite(filtered)):
        return np.asarray(filtered, dtype=np.float32)
    return audio


def apply_basebend_strict_bandwidth_filter(
    audio: np.ndarray,
    sr: int,
    lowcut: float | None = None,
    highcut: float | None = None,
    transition_hz: float = 120.0,
    ripple_db: float = 0.15,
    stopband_db: float = 90.0,
    zero_phase: bool = True,
    fallback_order: int = 10,
):
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) == 0 or (lowcut is None and highcut is None):
        return audio

    nyquist = 0.5 * sr
    lowcut_hz = None if lowcut is None else max(1.0, float(lowcut))
    highcut_hz = None if highcut is None else min(float(highcut), nyquist * 0.95)
    transition_hz = max(1.0, float(transition_hz))

    if lowcut_hz is not None and lowcut_hz >= nyquist:
        return audio
    if highcut_hz is not None and highcut_hz <= 0.0:
        return audio
    if lowcut_hz is not None and highcut_hz is not None and lowcut_hz >= highcut_hz:
        return audio

    try:
        if lowcut_hz is not None and highcut_hz is not None:
            stop_low_hz = max(1.0, lowcut_hz - transition_hz)
            stop_high_hz = min(nyquist * 0.98, highcut_hz + transition_hz)
            if stop_low_hz >= lowcut_hz or stop_high_hz <= highcut_hz:
                raise ValueError("Invalid strict bandpass transition region")
            wp = [lowcut_hz / nyquist, highcut_hz / nyquist]
            ws = [stop_low_hz / nyquist, stop_high_hz / nyquist]
        elif lowcut_hz is not None:
            stop_low_hz = max(1.0, lowcut_hz - transition_hz)
            if stop_low_hz >= lowcut_hz:
                raise ValueError("Invalid strict highpass transition region")
            wp = lowcut_hz / nyquist
            ws = stop_low_hz / nyquist
        else:
            stop_high_hz = min(nyquist * 0.98, highcut_hz + transition_hz)
            if stop_high_hz <= highcut_hz:
                raise ValueError("Invalid strict lowpass transition region")
            wp = highcut_hz / nyquist
            ws = stop_high_hz / nyquist

        sos = scipy.signal.iirdesign(
            wp=wp,
            ws=ws,
            gpass=float(ripple_db),
            gstop=float(stopband_db),
            analog=False,
            ftype="ellip",
            output="sos",
        )
    except ValueError:
        return apply_bandwidth_filter(
            audio,
            sr,
            lowcut=lowcut_hz,
            highcut=highcut_hz,
            order=max(int(fallback_order), 1),
            prototype="ellip",
            ripple_db=ripple_db,
            stopband_db=stopband_db,
        )

    try:
        if zero_phase:
            filtered = scipy.signal.sosfiltfilt(sos.astype(np.float64), audio.astype(np.float64))
        else:
            filtered = scipy.signal.sosfilt(sos.astype(np.float64), audio.astype(np.float64))
    except ValueError:
        filtered = scipy.signal.sosfilt(sos.astype(np.float64), audio.astype(np.float64))

    if np.all(np.isfinite(filtered)):
        return np.asarray(filtered, dtype=np.float32)

    return apply_bandwidth_filter(
        audio,
        sr,
        lowcut=lowcut_hz,
        highcut=highcut_hz,
        order=max(int(fallback_order), 1),
        prototype="ellip",
        ripple_db=ripple_db,
        stopband_db=stopband_db,
    )


def apply_configured_bandwidth_filter(
    audio: np.ndarray,
    sr: int,
    bandwidth_recipe: dict[str, Any],
    filter_cfg: dict[str, Any] | None,
):
    if not filter_cfg or not bool(filter_cfg.get("enabled", False)):
        return apply_bandwidth_filter(
            audio,
            sr,
            lowcut=bandwidth_recipe.get("lowcut"),
            highcut=bandwidth_recipe.get("highcut"),
            order=int(bandwidth_recipe.get("order", 5)),
        )

    profile = str(filter_cfg.get("profile", "")).strip().lower()
    if profile == "basebend_strict":
        return apply_basebend_strict_bandwidth_filter(
            audio,
            sr,
            lowcut=bandwidth_recipe.get("lowcut"),
            highcut=bandwidth_recipe.get("highcut"),
            transition_hz=float(filter_cfg.get("transition_hz", 120.0)),
            ripple_db=float(filter_cfg.get("passband_ripple_db", 0.15)),
            stopband_db=float(filter_cfg.get("stopband_db", 90.0)),
            zero_phase=bool(filter_cfg.get("zero_phase", True)),
            fallback_order=max(
                int(filter_cfg.get("fallback_order", bandwidth_recipe.get("order", 10))),
                int(bandwidth_recipe.get("order", 5)),
            ),
        )

    return apply_bandwidth_filter(
        audio,
        sr,
        lowcut=bandwidth_recipe.get("lowcut"),
        highcut=bandwidth_recipe.get("highcut"),
        order=int(bandwidth_recipe.get("order", 5)),
    )


def apply_resample_roundtrip(audio: np.ndarray, orig_sr: int, target_sr: int):
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) == 0 or orig_sr == target_sr:
        return audio
    gcd = math.gcd(int(orig_sr), int(target_sr))
    down_up = scipy.signal.resample_poly(audio, up=target_sr // gcd, down=orig_sr // gcd)
    roundtrip = scipy.signal.resample_poly(down_up, up=orig_sr // gcd, down=target_sr // gcd)
    if len(roundtrip) > len(audio):
        roundtrip = roundtrip[: len(audio)]
    elif len(roundtrip) < len(audio):
        roundtrip = np.pad(roundtrip, (0, len(audio) - len(roundtrip)))
    return np.asarray(roundtrip, dtype=np.float32)


def infer_final_bandwidth_recipe(recipe: dict[str, Any], sr: int):
    lowcut = None
    highcut = None
    order = 5

    bandpass = recipe.get("mic_bandpass")
    if bandpass is not None:
        lowcut = float(bandpass["low_freq"])
        highcut = float(bandpass["high_freq"])
        order = max(order, int(bandpass.get("order", 5)))

    distorter_params = recipe.get("mic_distorter_params", {})
    highpass = distorter_params.get("dac_highpass_cutoff_hz")
    if highpass is not None:
        lowcut = float(highpass) if lowcut is None else max(lowcut, float(highpass))

    lowpass = distorter_params.get("dac_lowpass_cutoff_hz")
    if lowpass is not None:
        highcut = float(lowpass) if highcut is None else min(highcut, float(lowpass))

    prepro_sample_rate_hz = distorter_params.get("prepro_sample_rate_hz")
    if prepro_sample_rate_hz is not None:
        prepro_highcut = 0.95 * 0.5 * float(prepro_sample_rate_hz)
        highcut = prepro_highcut if highcut is None else min(highcut, prepro_highcut)

    if lowcut is None and highcut is None:
        return None
    if highcut is not None:
        highcut = min(highcut, 0.95 * 0.5 * sr)
    if lowcut is not None:
        lowcut = max(1.0, lowcut)
    if lowcut is not None and highcut is not None and lowcut >= highcut:
        return None

    return {
        "lowcut": lowcut,
        "highcut": highcut,
        "order": order,
    }


def apply_real_gsm(audio: np.ndarray, sr: int, quality_name: str | None):
    quality = Resample.Quality.WindowedSinc
    if quality_name:
        quality = getattr(Resample.Quality, quality_name)
    board = Pedalboard([GSMFullRateCompressor(quality=quality)])
    return np.asarray(board(np.asarray(audio, dtype=np.float32), sr), dtype=np.float32)


def load_noise_chunk(noise_path: Path, target_sr: int, target_length: int, crop_seed: int):
    noise = load_and_resample(noise_path, target_sr)
    if len(noise) == 0:
        return np.zeros(target_length, dtype=np.float32)

    rng = np.random.default_rng(crop_seed)
    if len(noise) < target_length:
        offset = int(rng.integers(0, target_length - len(noise) + 1))
        noise = np.pad(
            noise,
            (offset, target_length - len(noise) - offset),
            mode="wrap",
        )
        return noise.astype(np.float32)

    start = int(rng.integers(0, len(noise) - target_length + 1))
    return noise[start:start + target_length].astype(np.float32)


def apply_noise_recipe(
    clean_reference: np.ndarray,
    nearend: np.ndarray,
    sr: int,
    recipe: dict[str, Any] | None,
    valid_samples: int | None = None,
):
    if recipe is None:
        return nearend.astype(np.float32), np.zeros_like(nearend, dtype=np.float32)

    noise = load_noise_chunk(
        Path(recipe["noise_path"]),
        sr,
        len(nearend),
        int(recipe["crop_seed"]),
    )

    gaussian_seed = recipe.get("gaussian_seed")
    if gaussian_seed is not None:
        noise_db = rms(noise, db=True)
        std = 10 ** ((noise_db - float(recipe.get("gaussian_db_reduction", 0.0))) / 20)
        rng = np.random.RandomState(int(gaussian_seed))
        gaussian_start_sample = max(0, min(int(recipe.get("gaussian_start_sample", 0)), len(noise)))
        gaussian_num_samples = int(recipe.get("gaussian_num_samples", len(noise)))
        gaussian_num_samples = min(max(gaussian_num_samples, 0), len(noise) - gaussian_start_sample)
        if gaussian_num_samples > 0:
            gaussian_noise = np.zeros(len(noise), dtype=np.float32)
            gaussian_end_sample = gaussian_start_sample + gaussian_num_samples
            gaussian_noise[gaussian_start_sample:gaussian_end_sample] = (
                std * rng.randn(gaussian_num_samples)
            ).astype(np.float32)
            noise = (noise + gaussian_noise).astype(np.float32)

    clean_rms = rms(clean_reference, valid_samples=valid_samples)
    noise_rms = rms(noise, valid_samples=valid_samples)
    if clean_rms < 1e-12:
        scalar = 1.0
    else:
        scalar = clean_rms / (noise_rms + 1e-12) / (10 ** (float(recipe["snr_db"]) / 20))
    scaled_noise = (scalar * noise).astype(np.float32)
    return (nearend + scaled_noise).astype(np.float32), scaled_noise


def apply_sig_recipe(
    clean_chunk: np.ndarray,
    sr: int,
    recipe: dict[str, Any],
    sig_cfg: dict[str, Any],
    pre_agc: AudioAugmentation | None,
    codec2_distorter: Codec2Distorter | None,
    distorter: Distorter,
    valid_samples: int | None = None,
):
    pre_agc_chunk = (
        pre_agc.apply_recipe(clean_chunk, sr, recipe.get("pre_agc"))
        if pre_agc is not None
        else clean_chunk.astype(np.float32, copy=True)
    )
    nearend = apply_gain_recipe(pre_agc_chunk, recipe["nearend_gain"])
    noise_recipe = recipe.get("nearend_noise")
    late_noise = noise_recipe is not None and bool(noise_recipe.get("apply_after_processing", False))
    if noise_recipe is not None and not late_noise:
        nearend, _ = apply_noise_recipe(pre_agc_chunk, nearend, sr, noise_recipe, valid_samples=valid_samples)

    normalize_level = recipe.get("nearend_normalize_level", None)
    if normalize_level is not None:
        nearend = normalize(nearend, target_level=float(normalize_level)).astype(np.float32)

    mic = nearend.astype(np.float32, copy=True)
    distorter_params = copy.deepcopy(recipe["mic_distorter_params"])
    # Move explicit high/low/band-pass constraints to the final shared bandwidth stage.
    distorter_params.pop("dac_highpass_cutoff_hz", None)
    distorter_params.pop("dac_lowpass_cutoff_hz", None)
    deferred_gsm_quality = None
    if late_noise and distorter_params.get("gsm_transmission_enabled") is True:
        deferred_gsm_quality = distorter_params.get("prepro_or_gsm_resample_quality")
        distorter_params.pop("gsm_transmission_enabled", None)
    mic, _ = distorter.apply_distortions(
        mic,
        sample_rate_hz=sr,
        params=distorter_params,
    )
    if codec2_distorter is not None:
        mic = codec2_distorter.apply(mic, sr, recipe.get("codec2"))
    if late_noise:
        mic, _ = apply_noise_recipe(mic, mic, sr, noise_recipe, valid_samples=valid_samples)
    if late_noise and recipe.get("codec2") is not None:
        mic = apply_resample_roundtrip(mic, sr, 8000)
    if deferred_gsm_quality is not None:
        mic = apply_real_gsm(mic, sr, deferred_gsm_quality)
    final_bandwidth = infer_final_bandwidth_recipe(recipe, sr)
    if final_bandwidth is not None:
        mic = apply_configured_bandwidth_filter(
            mic,
            sr,
            final_bandwidth,
            sig_cfg.get("onlinesynth_final_bandwidth_filter"),
        )
    mic = apply_output_clipping(mic, recipe.get("output_clipping"))
    return np.asarray(mic, dtype=np.float32)


def process_single_source_file(
    content_path: Path,
    content_paths: list[Path],
    style_paths: list[Path],
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    bg_weight_prob: float,
    dataset_mode: str,
    output_dir: Path,
    sig_cfg: dict[str, Any],
    distorter_params: dict[str, Any],
    sr: int,
    chunk_samples: int,
    base_seed: int,
    max_chunks: int | None,
    preserve_files: bool = False,
    no_pad: bool = False,
    stride_samples: int | None = None,
    min_tail_samples: int = 0,
    rttm_dir: Path | None = None,
):
    """
    Process one clean source file into one or more fixed-length generated samples.

    In triplet mode, content chunks are paired with a separate style clean chunk.
    In paired mode, only clean/noisy outputs are written.
    """
    file_seed = make_stable_seed(base_seed, content_path)
    random.seed(file_seed)
    np.random.seed(file_seed)

    try:
        audio_cache: dict[Path, np.ndarray] = {}
        distorter = Distorter(distorter_params)
        pre_agc = build_pre_agc(sig_cfg)
        codec2_distorter = build_codec2_distorter(sig_cfg)
        content_wav = load_and_resample(content_path, sr)
        starts = chunk_start_positions(len(content_wav), chunk_samples, stride_samples=stride_samples, min_tail_samples=min_tail_samples)
        if max_chunks is not None:
            starts = starts[:max_chunks]
        if not starts:
            return []
        style_candidates: list[Path] = []
        if dataset_mode == "triplet":
            style_candidates = [path for path in style_paths if path != content_path]
            if not style_candidates:
                raise ValueError(
                    f"No alternative style source available for content file {content_path}. "
                    "Each split must contain at least 2 distinct clean files."
                )

        file_metadata: list[dict[str, Any]] = []
        for chunk_idx, start in enumerate(starts):
            chunk_seed = make_stable_seed(file_seed, chunk_idx)
            random.seed(chunk_seed)
            np.random.seed(chunk_seed)

            if preserve_files:
                # Restrict chunk extraction to the single source file (no cross-file assembly)
                if start >= len(content_wav):
                    content_chunk = np.zeros(0, dtype=np.float32)
                    content_valid_samples = 0
                    content_components = []
                else:
                    end = min(len(content_wav), start + chunk_samples)
                    if no_pad:
                        content_chunk = content_wav[start:end].astype(np.float32, copy=False)
                        content_valid_samples = len(content_chunk)
                    else:
                        content_chunk, content_valid_samples = extract_chunk(
                            content_wav, start, chunk_samples, pad=True
                        )
                    content_components = [
                        {
                            "path": str(content_path),
                            "start_sample": int(start),
                            "num_samples": int(content_valid_samples),
                        }
                    ]
            else:
                content_chunk, content_valid_samples, content_components = assemble_chunk_from_file_sequence(
                    start_path=content_path,
                    start_sample=start,
                    ordered_paths=content_paths,
                    target_sr=sr,
                    chunk_samples=chunk_samples,
                    cache=audio_cache,
                )
            style_path = None
            style_start = None
            style_chunk = None
            style_valid_samples = None
            style_components = None
            if dataset_mode == "triplet":
                style_path = random.choice(style_candidates)
                style_wav_full = load_cached_audio(style_path, sr, audio_cache)
                if len(style_wav_full) > chunk_samples:
                    style_start = random.randint(0, len(style_wav_full) - chunk_samples)
                    style_chunk = style_wav_full[style_start:style_start + chunk_samples].astype(
                        np.float32, copy=False
                    )
                    style_valid_samples = chunk_samples
                    style_components = [
                        {
                            "path": str(style_path),
                            "start_sample": int(style_start),
                            "num_samples": int(chunk_samples),
                        }
                    ]
                else:
                    # When preserving files, don't assemble across other files; use the full style file as-is.
                    if preserve_files:
                        style_start = 0
                        style_chunk = style_wav_full.astype(np.float32, copy=False)
                        style_valid_samples = len(style_chunk)
                        style_components = [
                            {
                                "path": str(style_path),
                                "start_sample": 0,
                                "num_samples": int(style_valid_samples),
                            }
                        ]
                    else:
                        style_start = 0
                        remaining_style_paths = [path for path in style_candidates if path != style_path]
                        random.shuffle(remaining_style_paths)
                        style_order = [style_path] + remaining_style_paths
                        style_chunk, style_valid_samples, style_components = assemble_chunk_from_file_sequence(
                            start_path=style_path,
                            start_sample=0,
                            ordered_paths=style_order,
                            target_sr=sr,
                            chunk_samples=chunk_samples,
                            cache=audio_cache,
                        )

            recipe = sample_sig_recipe(
                distorter=distorter,
                pre_agc=pre_agc,
                codec2_distorter=codec2_distorter,
                sig_cfg=sig_cfg,
                bg_paths=bg_paths,
                preferred_bg_paths=preferred_bg_paths,
                non_preferred_bg_paths=non_preferred_bg_paths,
                bg_weight_prob=bg_weight_prob,
                reference_chunk=content_chunk,
                chunk_samples=len(content_chunk),
                sr=sr,
            )
            target_wav = apply_sig_recipe(
                content_chunk, sr, recipe, sig_cfg, pre_agc, codec2_distorter, distorter, valid_samples=content_valid_samples
            )
            style_wav = None
            if dataset_mode == "triplet":
                style_wav = apply_sig_recipe(
                    style_chunk, sr, recipe, sig_cfg, pre_agc, codec2_distorter, distorter, valid_samples=style_valid_samples
                )

            content_out = content_chunk.astype(np.float32, copy=True)
            target_out = target_wav.astype(np.float32, copy=True)
            
            # Align target_out to content_out using GCC-PHAT
            content_out, target_out = gcc_phat_align(content_out, target_out, max_shift=int(sr * 0.5))

            style_clean_out = None
            style_out = None
            if dataset_mode == "triplet":
                style_clean_out = style_chunk.astype(np.float32, copy=True)
                style_out = style_wav.astype(np.float32, copy=True)

            sample_id = build_sample_id(content_path, chunk_idx)
            
            # Crop RTTM
            rttm_output_rel = ""
            if rttm_dir is not None:
                source_rttm = Path(rttm_dir) / f"{content_path.stem}.rttm"
                if source_rttm.exists():
                    dest_rttm = output_dir / "rttm" / f"{sample_id}.rttm"
                    logger.info(
                        "RTTM: processing chunk %d of %s -> chunk_start=%.3fs, chunk_dur=%.3fs",
                        chunk_idx, content_path.name, start / sr, chunk_samples / sr,
                    )
                    crop_rttm_for_chunk(
                        source_rttm_path=source_rttm,
                        dest_rttm_path=dest_rttm,
                        chunk_start_sec=start / sr,
                        chunk_duration_sec=chunk_samples / sr,
                        file_id=sample_id,
                    )
                    rttm_output_rel = f"rttm/{sample_id}.rttm"
                else:
                    logger.warning(
                        "RTTM: source RTTM not found for %s (expected: %s)",
                        content_path.name, source_rttm,
                    )

            save_generated_sample(
                output_dir=output_dir,
                sample_id=sample_id,
                dataset_mode=dataset_mode,
                content_wav=content_out,
                style_clean_wav=style_clean_out,
                style_wav=style_out,
                target_wav=target_out,
                sr=sr,
            )

            rel_paths = build_sample_output_paths(dataset_mode, sample_id)
            if dataset_mode == "paired":
                file_metadata.append(
                    {
                        "sample_id": sample_id,
                        "clean": rel_paths["clean"],
                        "noisy": rel_paths["noisy"],
                        "rttm": rttm_output_rel if rttm_output_rel else None,
                        "clean_source": str(content_path),
                        "clean_chunk_start_sample": start,
                        "clean_valid_samples": content_valid_samples,
                        "chunk_written_samples": content_valid_samples,
                        "chunk_written_duration_sec": content_valid_samples / sr,
                        "clean_chunk_sources": content_components,
                        "chunk_num_samples": chunk_samples,
                        "chunk_duration_sec": chunk_samples / sr,
                        "global_scale": 1.0,
                        "final_output_normalized": False,
                        "recipe": sanitize_for_json(recipe),
                    }
                )
            else:
                file_metadata.append(
                    {
                        "sample_id": sample_id,
                        "content": rel_paths["content"],
                        "style_clean": rel_paths["style_clean"],
                        "style": rel_paths["style"],
                        "target": rel_paths["target"],
                        "rttm": rttm_output_rel if rttm_output_rel else None,
                        "content_source": str(content_path),
                        "style_clean_source": str(style_path),
                        "content_chunk_start_sample": start,
                        "style_chunk_start_sample": style_start,
                        "content_valid_samples": content_valid_samples,
                        "style_valid_samples": style_valid_samples,
                        "chunk_written_samples": content_valid_samples,
                        "chunk_written_duration_sec": content_valid_samples / sr,
                        "content_chunk_sources": content_components,
                        "style_chunk_sources": style_components,
                        "chunk_num_samples": chunk_samples,
                        "chunk_duration_sec": chunk_samples / sr,
                        "global_scale": 1.0,
                        "final_output_normalized": False,
                        "recipe": sanitize_for_json(recipe),
                    }
                )

        return file_metadata
    except Exception as exc:
        logger.warning(f"Failed to process {content_path}: {exc}")
        return []


def process_wrapper(args_tuple):
    """Wrapper for multiprocessing."""
    return process_single_source_file(*args_tuple)


def run_split(
    split_name: str,
    content_paths: list[Path],
    style_paths: list[Path],
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    bg_weight_prob: float,
    dataset_mode: str,
    output_dir: Path,
    sig_cfg: dict[str, Any],
    distorter_params: dict[str, Any],
    sr: int,
    chunk_samples: int,
    base_seed: int,
    nj: int,
    max_samples: int | None = None,
    preserve_files: bool = False,
    no_pad: bool = False,
    stride_samples: int | None = None,
    min_tail_samples: int = 0,
    progress_logger: ProgressLogWriter | None = None,
    rttm_dir: Path | None = None,
):
    metadata: list[dict[str, Any]] = []
    if not content_paths:
        if progress_logger is not None:
            progress_logger.register_split(split_name, total_source_files=0, target_triplets=0)
            progress_logger.mark_split_skipped(split_name, "no source files to process")
        return metadata
    if max_samples is not None and max_samples <= 0:
        logger.info("%s split: max_samples=%d, skipping generation.", split_name, max_samples)
        if progress_logger is not None:
            progress_logger.register_split(split_name, total_source_files=0, target_triplets=0)
            progress_logger.mark_split_skipped(split_name, f"max_samples={max_samples}")
        return metadata

    planned_paths, planned_total = plan_limited_content_paths(
        content_paths=content_paths,
        target_sr=sr,
        chunk_samples=chunk_samples,
        max_samples=max_samples,
        stride_samples=stride_samples,
        min_tail_samples=min_tail_samples,
    )
    if max_samples is not None:
        example_label_plural = get_dataset_example_label_plural(dataset_mode)
        logger.info(
            "%s split: limiting generation to at most %d %s across %d source file(s).",
            split_name,
            max_samples,
            example_label_plural,
            len(planned_paths),
        )
        if planned_total is not None and planned_total < max_samples:
            logger.info(
                "%s split: only %d %s are available under the requested cap.",
                split_name,
                planned_total,
                example_label_plural,
            )

    args_list = [
        (
            content_path,
            content_paths,
            style_paths,
            bg_paths,
            preferred_bg_paths,
            non_preferred_bg_paths,
            bg_weight_prob,
            dataset_mode,
            output_dir,
            sig_cfg,
            distorter_params,
            sr,
            chunk_samples,
            base_seed,
            max_chunks,
            preserve_files,
            no_pad,
            stride_samples,
            min_tail_samples,
            rttm_dir,
        )
        for content_path, max_chunks in planned_paths
    ]

    if progress_logger is not None:
        progress_logger.register_split(
            split_name,
            total_source_files=len(args_list),
            target_triplets=planned_total,
        )
        if not args_list:
            progress_logger.mark_split_skipped(split_name, "no planned source files after applying limits")
            return metadata
        progress_logger.mark_split_started(split_name)

    if nj > 1:
        with ProcessPoolExecutor(max_workers=nj) as executor:
            for file_metadata in tqdm(
                executor.map(process_wrapper, args_list),
                total=len(args_list),
                desc=split_name,
            ):
                metadata.extend(file_metadata)
                if progress_logger is not None:
                    progress_logger.update_split(
                        split_name,
                        completed_source_files_delta=1,
                        generated_triplets_delta=len(file_metadata),
                    )
    else:
        for args_tuple in tqdm(args_list, desc=split_name):
            file_metadata = process_wrapper(args_tuple)
            metadata.extend(file_metadata)
            if progress_logger is not None:
                progress_logger.update_split(
                    split_name,
                    completed_source_files_delta=1,
                    generated_triplets_delta=len(file_metadata),
                )
    if progress_logger is not None:
        progress_logger.mark_split_finished(split_name)
    return metadata


def generate_pure_noise_samples(
    split_name: str,
    output_dir: Path,
    sig_cfg: dict[str, Any],
    bg_paths: list[Path],
    preferred_bg_paths: list[Path],
    non_preferred_bg_paths: list[Path],
    bg_weight_prob: float,
    sr: int,
    chunk_samples: int,
    base_seed: int,
    num_samples: int,
    progress_logger: ProgressLogWriter | None = None,
):
    num_samples = max(0, int(num_samples))
    if num_samples <= 0:
        return []
    if not bg_paths:
        raise ValueError("Pure noise samples requested, but no background-noise files were found.")

    if progress_logger is not None:
        progress_logger.add_split_target(split_name, num_samples)

    metadata: list[dict[str, Any]] = []
    silence = np.zeros(chunk_samples, dtype=np.float32)
    for sample_idx in tqdm(range(num_samples), desc=f"{split_name}-PureNoise"):
        sample_seed = make_stable_seed(base_seed, split_name, "pure_noise", sample_idx)
        random.seed(sample_seed)
        np.random.seed(sample_seed)

        noise_recipe = sample_pure_noise_recipe(
            sig_cfg=sig_cfg,
            bg_paths=bg_paths,
            preferred_bg_paths=preferred_bg_paths,
            non_preferred_bg_paths=non_preferred_bg_paths,
            chunk_samples=chunk_samples,
            bg_weight_prob=bg_weight_prob,
        )
        noisy_wav, _ = apply_noise_recipe(silence, silence, sr, noise_recipe)
        sample_id = build_pure_noise_sample_id(split_name, sample_idx)
        save_generated_sample(
            output_dir=output_dir,
            sample_id=sample_id,
            dataset_mode="paired",
            content_wav=silence,
            target_wav=noisy_wav,
            sr=sr,
        )
        rel_paths = build_sample_output_paths("paired", sample_id)
        metadata.append(
            {
                "sample_id": sample_id,
                "sample_type": "pure_noise",
                "clean": rel_paths["clean"],
                "noisy": rel_paths["noisy"],
                "clean_source": None,
                "clean_is_silence": True,
                "clean_chunk_start_sample": None,
                "clean_valid_samples": 0,
                "clean_chunk_sources": [],
                "noise_source": str(noise_recipe["noise_path"]),
                "chunk_num_samples": chunk_samples,
                "chunk_duration_sec": chunk_samples / sr,
                "global_scale": 1.0,
                "final_output_normalized": False,
                "recipe": sanitize_for_json(
                    {
                        "pure_noise": True,
                        "nearend_noise": noise_recipe,
                    }
                ),
            }
        )
        if progress_logger is not None:
            progress_logger.update_split(
                split_name,
                completed_source_files_delta=0,
                generated_triplets_delta=1,
            )
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Generate SIG-style triplets or paired clean/noisy datasets"
    )
    parser.add_argument(
        "--fg_dir",
        type=Path,
        nargs="+",
        default=None,
        help="Directory(s) containing clean speech audio; defaults to datagen_runtime.fg_dir",
    )
    parser.add_argument(
        "--bg_dir",
        type=Path,
        nargs="*",
        default=None,
        help="Optional directory(s) containing background/noise audio; defaults to datagen_runtime.bg_dir",
    )
    parser.add_argument(
        "--rir_dir",
        type=Path,
        nargs="*",
        default=None,
        help="Optional directory(s) containing RIR wav files for SIG convolution reverb; defaults to datagen_runtime.rir_dir",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory; defaults to datagen_runtime.output_dir",
    )
    parser.add_argument(
        "--rttm_dir",
        type=Path,
        default=None,
        help="Optional directory containing source RTTM files to crop based on chunks",
    )
    parser.add_argument(
        "--dataset_mode",
        type=str,
        choices=DATASET_MODE_CHOICES,
        default=None,
        help="Dataset layout to generate; defaults to datagen_runtime.dataset_mode or triplet",
    )
    parser.add_argument(
        "--pure_noise_samples",
        type=int,
        default=None,
        help="Extra pure-noise pairs to generate in paired mode; defaults to datagen_runtime.pure_noise_samples or 0",
    )
    parser.add_argument(
        "--sig_config",
        type=Path,
        default=Path(__file__).with_name("synthesizer_config_v0.yaml"),
        help="Path to the copied SIG synthesizer config",
    )
    parser.add_argument("--sr", type=int, default=None, help="Target sample rate; defaults to datagen_runtime.sr")
    parser.add_argument(
        "--chunk_sec",
        type=float,
        default=None,
        help="Chunk duration in seconds; defaults to datagen_runtime.chunk_sec",
    )
    parser.add_argument(
        "--val_num",
        type=int,
        default=None,
        help="Number of validation source files; defaults to datagen_runtime.val_num",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional maximum number of examples to generate; defaults to datagen_runtime.max_samples",
    )
    parser.add_argument("--test_mode", action="store_true", help="Generate only a test split")
    parser.add_argument("--nj", type=int, default=None, help="Number of parallel workers; defaults to datagen_runtime.nj")
    parser.add_argument("--seed", type=int, default=None, help="Random seed; defaults to datagen_runtime.seed")
    parser.add_argument(
        "--preserve_files",
        action="store_true",
        default=True,
        help="Do not assemble chunks across multiple input files; keep chunks sourced from a single file (default: True)",
    )
    parser.add_argument(
        "--no_pad",
        action="store_true",
        default=True,
        help="Do not zero-pad short chunks to fixed length; write actual length to output (default: True)",
    )
    parser.add_argument(
        "--stride_sec",
        type=float,
        default=None,
        help="Frame stride in seconds between successive chunks (default: chunk_sec for non-overlap)",
    )
    parser.add_argument(
        "--min_tail_sec",
        type=float,
        default=0.0,
        help="Minimum tail length in seconds to keep the final short chunk; tails shorter than this are dropped (default: 0.0)",
    )
    parser.add_argument(
        "--bg_prob",
        type=float,
        default=None,
        help="Override probability of adding background noise to the nearend signal",
    )
    parser.add_argument(
        "--rir_prob",
        type=float,
        default=None,
        help="Probability of applying external room impulse responses when --rir_dir is provided",
    )
    parser.add_argument(
        "--bg_weight_dir",
        type=Path,
        default=None,
        help="Optional preferred background-noise directory that should be sampled with a fixed share when noise is enabled",
    )
    parser.add_argument(
        "--bg_weight_prob",
        type=float,
        default=None,
        help="Conditional share of noisy examples that should draw background noise from --bg_weight_dir",
    )
    parser.add_argument(
        "--progress_log",
        type=Path,
        default=None,
        help="Path to the periodic progress log; defaults to <output_dir>/log.txt",
    )
    parser.add_argument(
        "--progress_interval_sec",
        type=float,
        default=1800.0,
        help="How often to append a progress snapshot to the log file",
    )
    args = parser.parse_args()

    with open(args.sig_config) as handle:
        sig_cfg = yaml.load(handle, Loader=yaml.FullLoader)
    sig_cfg = copy.deepcopy(sig_cfg)
    codec2_cfg = sig_cfg.get("onlinesynth_codec2")
    if codec2_cfg and codec2_cfg.get("build_dir") is not None:
        build_dir = Path(codec2_cfg["build_dir"])
        if not build_dir.is_absolute():
            codec2_cfg["build_dir"] = str((args.sig_config.parent / build_dir).resolve())
    args = apply_datagen_runtime_defaults(args, sig_cfg)

    if not args.fg_dir:
        raise ValueError("Missing fg_dir. Set --fg_dir or datagen_runtime.fg_dir in the YAML.")
    if args.output_dir is None:
        raise ValueError("Missing output_dir. Set --output_dir or datagen_runtime.output_dir in the YAML.")

    if args.chunk_sec <= 0:
        raise ValueError("--chunk_sec must be positive")
    if args.max_samples is not None and args.max_samples < 0:
        raise ValueError("--max_samples must be non-negative")
    if args.pure_noise_samples < 0:
        raise ValueError("--pure_noise_samples must be non-negative")
    if args.bg_prob is not None and not 0.0 <= args.bg_prob <= 1.0:
        raise ValueError("--bg_prob must be in [0.0, 1.0]")
    if not 0.0 <= args.rir_prob <= 1.0:
        raise ValueError("--rir_prob must be in [0.0, 1.0]")
    if not 0.0 <= args.bg_weight_prob <= 1.0:
        raise ValueError("--bg_weight_prob must be in [0.0, 1.0]")
    if args.progress_interval_sec <= 0:
        raise ValueError("--progress_interval_sec must be positive")
    if args.pure_noise_samples > 0 and args.dataset_mode != "paired":
        raise ValueError("--pure_noise_samples is only supported when --dataset_mode is paired")

    codec2_distorter = build_codec2_distorter(sig_cfg)
    if codec2_distorter is not None:
        logger.info(
            "Codec2 module enabled with likelihood=%.3f and %d mode(s) from %s",
            float(sig_cfg["onlinesynth_codec2"].get("likelihood", 1.0)),
            len(sig_cfg["onlinesynth_codec2"].get("modes", {})),
            sig_cfg["onlinesynth_codec2"]["build_dir"],
        )

    sig_cfg["onlinesynth_sampling_rate"] = args.sr
    sig_cfg["onlinesynth_duration"] = args.chunk_sec
    if args.bg_prob is not None:
        sig_cfg["onlinesynth_nearend_prop_noisy"] = args.bg_prob

    random.seed(args.seed)
    np.random.seed(args.seed)

    chunk_samples = int(round(args.chunk_sec * args.sr))
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")

    example_label_plural = get_dataset_example_label_plural(args.dataset_mode)
    split_subdirs = get_dataset_subdirs(args.dataset_mode)
    if args.test_mode:
        split_dir = args.output_dir / "test"
        for subdir in split_subdirs:
            (split_dir / subdir).mkdir(parents=True, exist_ok=True)
    else:
        for split_name in ("train", "val"):
            split_dir = args.output_dir / split_name
            for subdir in split_subdirs:
                (split_dir / subdir).mkdir(parents=True, exist_ok=True)

    progress_log_path = args.progress_log if args.progress_log is not None else (args.output_dir / "log.txt")
    progress_logger = ProgressLogWriter(
        progress_log_path,
        args.progress_interval_sec,
        sample_label_plural=example_label_plural,
    )
    logger.info(
        "Periodic progress log: %s (update every %.0f seconds)",
        progress_log_path,
        args.progress_interval_sec,
    )

    try:
        fg_paths = collect_audio_files(args.fg_dir)
        bg_paths = collect_audio_files(args.bg_dir)
        rir_paths = collect_audio_files(args.rir_dir)

        logger.info(f"Found {len(fg_paths)} clean files from {len(args.fg_dir)} dir(s)")
        logger.info(f"Found {len(bg_paths)} noise files from {len(args.bg_dir)} dir(s)")
        logger.info(f"Found {len(rir_paths)} RIR files from {len(args.rir_dir)} dir(s)")
        logger.info("Dataset mode: %s (%s)", args.dataset_mode, example_label_plural)
        logger.info("Requested extra pure-noise samples: %d", args.pure_noise_samples)

        if len(fg_paths) == 0 and not (args.dataset_mode == "paired" and args.pure_noise_samples > 0):
            raise ValueError(f"No clean audio files found in {args.fg_dir}")

        if not bg_paths and sig_cfg.get("onlinesynth_nearend_prop_noisy", 0.0) > 0:
            logger.warning("No noise files found; disabling SIG nearend noise mixing.")
            sig_cfg["onlinesynth_nearend_prop_noisy"] = 0.0
        if args.pure_noise_samples > 0 and not bg_paths:
            raise ValueError("Pure noise samples requested, but no background-noise files were found in bg_dir.")

        preferred_bg_paths: list[Path] = []
        non_preferred_bg_paths = list(bg_paths)
        if args.bg_weight_dir is not None:
            preferred_bg_paths = [path for path in bg_paths if path_is_within_directory(path, args.bg_weight_dir)]
            if not preferred_bg_paths:
                logger.warning(
                    "No background files found under preferred dir %s; weighted noise sampling will fall back to uniform selection.",
                    args.bg_weight_dir,
                )
            else:
                preferred_bg_path_set = set(preferred_bg_paths)
                non_preferred_bg_paths = [path for path in bg_paths if path not in preferred_bg_path_set]
                logger.info(
                    "Preferred background-noise dir %s matched %d files; noisy samples will draw %.2f of their noise from this pool when possible.",
                    args.bg_weight_dir,
                    len(preferred_bg_paths),
                    args.bg_weight_prob,
                )

        distorter_params = build_distorter_params(sig_cfg, rir_paths, args.rir_prob)
        runtime_overrides = build_runtime_overrides(args, sig_cfg)
        used_config_payload = build_used_config_payload(args, sig_cfg, chunk_samples)

        if args.test_mode:
            test_dir = args.output_dir / "test"
            if args.dataset_mode == "triplet" and (args.max_samples is None or args.max_samples > 0):
                validate_style_pool("test", fg_paths)
            logger.info(f"Test mode: processing {len(fg_paths)} source files")
            test_metadata = run_split(
                split_name="Test",
                content_paths=fg_paths,
                style_paths=fg_paths,
                bg_paths=bg_paths,
                preferred_bg_paths=preferred_bg_paths,
                non_preferred_bg_paths=non_preferred_bg_paths,
                bg_weight_prob=args.bg_weight_prob,
                dataset_mode=args.dataset_mode,
                output_dir=test_dir,
                sig_cfg=sig_cfg,
                distorter_params=distorter_params,
                sr=args.sr,
                chunk_samples=chunk_samples,
                base_seed=args.seed,
                nj=args.nj,
                max_samples=args.max_samples,
                preserve_files=args.preserve_files,
                no_pad=args.no_pad,
                stride_samples=(None if args.stride_sec is None else int(round(args.stride_sec * args.sr))),
                min_tail_samples=int(round(args.min_tail_sec * args.sr)),
                progress_logger=progress_logger,
                rttm_dir=args.rttm_dir,
            )
            pure_noise_test_metadata: list[dict[str, Any]] = []
            if args.pure_noise_samples > 0:
                logger.info("Test split: generating %d extra pure-noise pairs.", args.pure_noise_samples)
                pure_noise_test_metadata = generate_pure_noise_samples(
                    split_name="Test",
                    output_dir=test_dir,
                    sig_cfg=sig_cfg,
                    bg_paths=bg_paths,
                    preferred_bg_paths=preferred_bg_paths,
                    non_preferred_bg_paths=non_preferred_bg_paths,
                    bg_weight_prob=args.bg_weight_prob,
                    sr=args.sr,
                    chunk_samples=chunk_samples,
                    base_seed=make_stable_seed(args.seed, "test", "pure_noise"),
                    num_samples=args.pure_noise_samples,
                    progress_logger=progress_logger,
                )
                test_metadata.extend(pure_noise_test_metadata)

            metadata = {
                "dataset_mode": args.dataset_mode,
                "pure_noise_samples": args.pure_noise_samples,
                "sr": args.sr,
                "chunk_sec": args.chunk_sec,
                "chunk_num_samples": chunk_samples,
                "max_samples": args.max_samples,
                "sig_config": str(args.sig_config),
                "bg_prob": sig_cfg.get("onlinesynth_nearend_prop_noisy"),
                "bg_weight_dir": None if args.bg_weight_dir is None else str(args.bg_weight_dir),
                "bg_weight_prob": args.bg_weight_prob,
                "rir_prob": args.rir_prob,
                "fg_dirs": [str(directory) for directory in args.fg_dir],
                "bg_dirs": [str(directory) for directory in args.bg_dir],
                "rir_dirs": [str(directory) for directory in args.rir_dir],
                "num_test_source_files": len(fg_paths),
                f"num_test_{example_label_plural}": len(test_metadata),
                "num_test_examples": len(test_metadata),
                "num_test_pure_noise_examples": len(pure_noise_test_metadata),
                "test": test_metadata,
            }
            with open(args.output_dir / "metadata_test.json", "w") as handle:
                json.dump(metadata, handle, indent=2)

            config = {
                "preprocessed_dir": str(args.output_dir),
                "dataset_mode": args.dataset_mode,
                "pure_noise_samples": args.pure_noise_samples,
                "sr": args.sr,
                "chunk_sec": args.chunk_sec,
                "max_samples": args.max_samples,
                "sig_config": str(args.sig_config),
                "bg_prob": sig_cfg.get("onlinesynth_nearend_prop_noisy"),
                "bg_weight_dir": None if args.bg_weight_dir is None else str(args.bg_weight_dir),
                "bg_weight_prob": args.bg_weight_prob,
                "rir_prob": args.rir_prob,
                "runtime_overrides": runtime_overrides,
                "used_config": str(args.output_dir / "used_config_test.yaml"),
            }
            config.update(build_split_config_dirs("test", test_dir, args.dataset_mode))
            with open(args.output_dir / "config_test.json", "w") as handle:
                json.dump(config, handle, indent=2)
            write_used_config(args.output_dir / "used_config_test.yaml", used_config_payload)

            progress_logger.mark_done()
            logger.info(f"Done! Generated {len(test_metadata)} test {example_label_plural}")
            logger.info(f"Test: {test_dir}")
            return

        random.shuffle(fg_paths)
        num_val = min(args.val_num, max(0, len(fg_paths) - 1))
        val_fg_paths = fg_paths[:num_val]
        train_fg_paths = fg_paths[num_val:]
        train_pure_noise_samples, val_pure_noise_samples = split_count_by_weights(
            args.pure_noise_samples,
            len(train_fg_paths),
            len(val_fg_paths),
        )
        if len(train_fg_paths) == 0 and len(val_fg_paths) == 0 and args.pure_noise_samples > 0:
            train_pure_noise_samples = args.pure_noise_samples
            val_pure_noise_samples = 0

        desired_val_budget = None
        desired_train_budget = None
        if args.max_samples is not None:
            total_split_files = len(train_fg_paths) + len(val_fg_paths)
            desired_val_budget = 0
            if total_split_files > 0 and len(val_fg_paths) > 0:
                desired_val_budget = (args.max_samples * len(val_fg_paths)) // total_split_files
            desired_train_budget = args.max_samples - desired_val_budget
            logger.info(
                "Requested max_samples=%d total; initial val/train budgets are %d/%d based on source-file counts.",
                args.max_samples,
                desired_val_budget,
                desired_train_budget,
            )

        logger.info(
            f"Processing {len(val_fg_paths)} validation source files first and "
            f"{len(train_fg_paths)} training source files second"
        )

        train_dir = args.output_dir / "train"
        val_dir = args.output_dir / "val"

        if args.dataset_mode == "triplet" and val_fg_paths and (desired_val_budget is None or desired_val_budget > 0):
            validate_style_pool("val", val_fg_paths)
        val_metadata = run_split(
            split_name="Val",
            content_paths=val_fg_paths,
            style_paths=val_fg_paths,
            bg_paths=bg_paths,
            preferred_bg_paths=preferred_bg_paths,
            non_preferred_bg_paths=non_preferred_bg_paths,
            bg_weight_prob=args.bg_weight_prob,
            dataset_mode=args.dataset_mode,
            output_dir=val_dir,
            sig_cfg=sig_cfg,
            distorter_params=distorter_params,
            sr=args.sr,
            chunk_samples=chunk_samples,
            base_seed=make_stable_seed(args.seed, "val"),
            nj=args.nj,
            max_samples=desired_val_budget,
            preserve_files=args.preserve_files,
            no_pad=args.no_pad,
            stride_samples=(None if args.stride_sec is None else int(round(args.stride_sec * args.sr))),
            min_tail_samples=int(round(args.min_tail_sec * args.sr)),
            progress_logger=progress_logger,
            rttm_dir=args.rttm_dir,
        )
        train_budget = None if args.max_samples is None else max(0, args.max_samples - len(val_metadata))
        if args.max_samples is not None:
            logger.info(
                "Val split produced %d %s; remaining budget for train is %d.",
                len(val_metadata),
                example_label_plural,
                train_budget,
            )
        pure_noise_val_metadata: list[dict[str, Any]] = []
        if val_pure_noise_samples > 0:
            logger.info("Val split: generating %d extra pure-noise pairs.", val_pure_noise_samples)
            pure_noise_val_metadata = generate_pure_noise_samples(
                split_name="Val",
                output_dir=val_dir,
                sig_cfg=sig_cfg,
                bg_paths=bg_paths,
                preferred_bg_paths=preferred_bg_paths,
                non_preferred_bg_paths=non_preferred_bg_paths,
                bg_weight_prob=args.bg_weight_prob,
                sr=args.sr,
                chunk_samples=chunk_samples,
                base_seed=make_stable_seed(args.seed, "val", "pure_noise"),
                num_samples=val_pure_noise_samples,
                progress_logger=progress_logger,
            )
            val_metadata.extend(pure_noise_val_metadata)
        if args.dataset_mode == "triplet" and train_fg_paths and (train_budget is None or train_budget > 0):
            validate_style_pool("train", train_fg_paths)
        train_metadata = run_split(
            split_name="Train",
            content_paths=train_fg_paths,
            style_paths=train_fg_paths,
            bg_paths=bg_paths,
            preferred_bg_paths=preferred_bg_paths,
            non_preferred_bg_paths=non_preferred_bg_paths,
            bg_weight_prob=args.bg_weight_prob,
            dataset_mode=args.dataset_mode,
            output_dir=train_dir,
            sig_cfg=sig_cfg,
            distorter_params=distorter_params,
            sr=args.sr,
            chunk_samples=chunk_samples,
            base_seed=make_stable_seed(args.seed, "train"),
            nj=args.nj,
            max_samples=train_budget,
            preserve_files=args.preserve_files,
            no_pad=args.no_pad,
            stride_samples=(None if args.stride_sec is None else int(round(args.stride_sec * args.sr))),
            min_tail_samples=int(round(args.min_tail_sec * args.sr)),
            progress_logger=progress_logger,
            rttm_dir=args.rttm_dir,
        )
        pure_noise_train_metadata: list[dict[str, Any]] = []
        if train_pure_noise_samples > 0:
            logger.info("Train split: generating %d extra pure-noise pairs.", train_pure_noise_samples)
            pure_noise_train_metadata = generate_pure_noise_samples(
                split_name="Train",
                output_dir=train_dir,
                sig_cfg=sig_cfg,
                bg_paths=bg_paths,
                preferred_bg_paths=preferred_bg_paths,
                non_preferred_bg_paths=non_preferred_bg_paths,
                bg_weight_prob=args.bg_weight_prob,
                sr=args.sr,
                chunk_samples=chunk_samples,
                base_seed=make_stable_seed(args.seed, "train", "pure_noise"),
                num_samples=train_pure_noise_samples,
                progress_logger=progress_logger,
            )
            train_metadata.extend(pure_noise_train_metadata)

        metadata = {
            "dataset_mode": args.dataset_mode,
            "pure_noise_samples": args.pure_noise_samples,
            "sr": args.sr,
            "chunk_sec": args.chunk_sec,
            "chunk_num_samples": chunk_samples,
            "max_samples": args.max_samples,
            "sig_config": str(args.sig_config),
            "bg_prob": sig_cfg.get("onlinesynth_nearend_prop_noisy"),
            "bg_weight_dir": None if args.bg_weight_dir is None else str(args.bg_weight_dir),
            "bg_weight_prob": args.bg_weight_prob,
            "rir_prob": args.rir_prob,
            "fg_dirs": [str(directory) for directory in args.fg_dir],
            "bg_dirs": [str(directory) for directory in args.bg_dir],
            "rir_dirs": [str(directory) for directory in args.rir_dir],
            "val_num_source_files": args.val_num,
            "num_train_source_files": len(train_fg_paths),
            "num_val_source_files": len(val_fg_paths),
            f"num_train_{example_label_plural}": len(train_metadata),
            f"num_val_{example_label_plural}": len(val_metadata),
            "num_train_examples": len(train_metadata),
            "num_val_examples": len(val_metadata),
            "num_train_pure_noise_examples": len(pure_noise_train_metadata),
            "num_val_pure_noise_examples": len(pure_noise_val_metadata),
            "train": train_metadata,
            "val": val_metadata,
        }
        with open(args.output_dir / "metadata.json", "w") as handle:
            json.dump(metadata, handle, indent=2)

        config = {
            "preprocessed_dir": str(args.output_dir),
            "dataset_mode": args.dataset_mode,
            "pure_noise_samples": args.pure_noise_samples,
            "sr": args.sr,
            "chunk_sec": args.chunk_sec,
            "max_samples": args.max_samples,
            "sig_config": str(args.sig_config),
            "bg_prob": sig_cfg.get("onlinesynth_nearend_prop_noisy"),
            "bg_weight_dir": None if args.bg_weight_dir is None else str(args.bg_weight_dir),
            "bg_weight_prob": args.bg_weight_prob,
            "rir_prob": args.rir_prob,
            "runtime_overrides": runtime_overrides,
            "used_config": str(args.output_dir / "used_config.yaml"),
        }
        config.update(build_split_config_dirs("train", train_dir, args.dataset_mode))
        config.update(build_split_config_dirs("val", val_dir, args.dataset_mode))
        with open(args.output_dir / "config.json", "w") as handle:
            json.dump(config, handle, indent=2)
        write_used_config(args.output_dir / "used_config.yaml", used_config_payload)

        progress_logger.mark_done()
        logger.info(
            f"Done! Generated {len(train_metadata)} training {example_label_plural} and "
            f"{len(val_metadata)} validation {example_label_plural}"
        )
        logger.info(f"Train: {train_dir}")
        logger.info(f"Val: {val_dir}")
    except Exception as exc:
        progress_logger.mark_failed(exc)
        raise
    finally:
        progress_logger.close()


if __name__ == "__main__":
    main()
