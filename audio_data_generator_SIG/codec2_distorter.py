from __future__ import annotations

import copy
import math
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal


SPEECH_SAMPLE_RATE = 8000


class Codec2Distorter:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = copy.deepcopy(cfg)
        self.build_dir = Path(self.cfg["build_dir"])
        self.c2enc = self.build_dir / "src" / "c2enc"
        self.c2dec = self.build_dir / "src" / "c2dec"
        self.modes = copy.deepcopy(self.cfg.get("modes", {}))

        if not self.modes:
            raise ValueError("onlinesynth_codec2.modes must not be empty when codec2 is enabled")
        if not self.c2enc.exists():
            raise FileNotFoundError(f"Missing codec2 encoder binary: {self.c2enc}")
        if not self.c2dec.exists():
            raise FileNotFoundError(f"Missing codec2 decoder binary: {self.c2dec}")

    def sample_recipe(self):
        if not self.cfg.get("enabled", False):
            return None
        if random.random() >= float(self.cfg.get("likelihood", 1.0)):
            return None

        mode_names = list(self.modes.keys())
        weights = [float(self.modes[mode]) for mode in mode_names]
        if sum(max(0.0, weight) for weight in weights) <= 0.0:
            return None
        mode = random.choices(mode_names, weights=weights, k=1)[0]
        return {"mode": str(mode)}

    def apply(self, audio: np.ndarray, output_sr: int, recipe: dict[str, Any] | None):
        if recipe is None:
            return np.asarray(audio, dtype=np.float32)

        input_8k = self._resample_audio(audio, output_sr, SPEECH_SAMPLE_RATE)

        with tempfile.TemporaryDirectory(prefix="sig_codec2_") as temp_dir:
            temp_dir_path = Path(temp_dir)
            raw_in = temp_dir_path / "input.raw"
            bitstream = temp_dir_path / "encoded.c2"
            raw_out = temp_dir_path / "decoded.raw"

            self._write_raw_pcm16(raw_in, input_8k)
            _run_command([str(self.c2enc), recipe["mode"], str(raw_in), str(bitstream)])
            _run_command([str(self.c2dec), recipe["mode"], str(bitstream), str(raw_out)])

            decoded_8k = self._read_raw_pcm16(raw_out)

        decoded = self._resample_audio(decoded_8k, SPEECH_SAMPLE_RATE, output_sr)
        return self._fix_length(decoded, len(audio))

    @staticmethod
    def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int):
        audio = np.asarray(audio, dtype=np.float32)
        if orig_sr == target_sr:
            return audio.astype(np.float32, copy=False)
        if len(audio) == 0:
            return np.zeros(0, dtype=np.float32)
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = target_sr // gcd
        down = orig_sr // gcd
        resampled = scipy.signal.resample_poly(audio, up=up, down=down)
        return np.asarray(resampled, dtype=np.float32)

    @staticmethod
    def _fix_length(audio: np.ndarray, target_length: int):
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) == target_length:
            return audio
        if len(audio) > target_length:
            return audio[:target_length].astype(np.float32, copy=False)
        return np.pad(audio, (0, target_length - len(audio))).astype(np.float32)

    @staticmethod
    def _write_raw_pcm16(path: Path, audio: np.ndarray):
        audio = np.asarray(audio, dtype=np.float32)
        pcm = np.clip(audio, -1.0, 1.0)
        pcm = np.round(pcm * 32767.0).astype(np.int16)
        pcm.tofile(str(path))

    @staticmethod
    def _read_raw_pcm16(path: Path):
        if not path.exists():
            return np.zeros(0, dtype=np.float32)
        pcm = np.fromfile(str(path), dtype=np.int16)
        if pcm.size == 0:
            return np.zeros(0, dtype=np.float32)
        return (pcm.astype(np.float32) / 32768.0).astype(np.float32)


def _run_command(cmd: list[str]):
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Command failed with code "
            f"{proc.returncode}: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout.strip()}\n"
            f"stderr:\n{proc.stderr.strip()}"
        )
