from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np


DEFAULT_AGC_CONFIG: dict[str, Any] = {
    "enabled": True,
    "likelihood": 0.6,
    "mode_probabilities": {
        "sudden_spikes": 0.15,
        "gradual_increase": 0.15,
        "gradual_decrease": 0.15,
        "volume_fluctuation": 0.15,
    },
    "sudden_spikes": {
        "spike_intensity": [2.0, 5.0],
        "spike_duration_sec": [0.1, 0.3],
        "num_spikes": [1, 3],
        "frame_length_sec": 0.025,
        "hop_length_sec": 0.010,
        "energy_percentile": 60.0,
    },
    "gradual_increase": {
        "start_multiplier": [0.8, 1.2],
        "end_multiplier": [2.5, 3.5],
    },
    "gradual_decrease": {
        "start_multiplier": [1.5, 3.0],
        "end_multiplier": [0.2, 0.5],
    },
    "volume_fluctuation": {
        "base_multiplier": 1.0,
        "fluctuation_depth": [0.5, 1.5],
        "frequency_hz": [0.5, 1.5],
        "min_multiplier": 0.1,
    },
}


class AudioAugmentation:
    MODES = (
        "sudden_spikes",
        "gradual_increase",
        "gradual_decrease",
        "volume_fluctuation",
    )

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = copy.deepcopy(DEFAULT_AGC_CONFIG)
        if config is not None:
            self._deep_update(self.config, config)

    def sample_recipe(self, audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
        if not self.config.get("enabled", True):
            return {"mode": "none"}
        if random.random() >= self._resolve_apply_probability():
            return {"mode": "none"}

        mode = self._sample_mode()
        recipe: dict[str, Any] = {"mode": mode}
        if mode == "none":
            return recipe

        if mode == "sudden_spikes":
            mode_cfg = self.config["sudden_spikes"]
            spike_duration_sec = self._sample_uniform(mode_cfg["spike_duration_sec"])
            num_spikes = self._sample_int(mode_cfg["num_spikes"])
            recipe.update(
                {
                    "spike_intensity": self._sample_uniform(mode_cfg["spike_intensity"]),
                    "spike_duration_sec": spike_duration_sec,
                    "num_spikes": num_spikes,
                    "spike_positions_sec": self._sample_spike_positions(
                        audio=audio,
                        sample_rate=sample_rate,
                        spike_duration_sec=spike_duration_sec,
                        num_spikes=num_spikes,
                        frame_length_sec=float(mode_cfg.get("frame_length_sec", 0.025)),
                        hop_length_sec=float(mode_cfg.get("hop_length_sec", 0.010)),
                        energy_percentile=float(mode_cfg.get("energy_percentile", 60.0)),
                    ),
                }
            )
            return recipe

        if mode == "gradual_increase":
            mode_cfg = self.config["gradual_increase"]
            recipe.update(
                {
                    "start_multiplier": self._sample_uniform(mode_cfg["start_multiplier"]),
                    "end_multiplier": self._sample_uniform(mode_cfg["end_multiplier"]),
                }
            )
            return recipe

        if mode == "gradual_decrease":
            mode_cfg = self.config["gradual_decrease"]
            recipe.update(
                {
                    "start_multiplier": self._sample_uniform(mode_cfg["start_multiplier"]),
                    "end_multiplier": self._sample_uniform(mode_cfg["end_multiplier"]),
                }
            )
            return recipe

        if mode == "volume_fluctuation":
            mode_cfg = self.config["volume_fluctuation"]
            recipe.update(
                {
                    "base_multiplier": self._as_float(mode_cfg.get("base_multiplier", 1.0)),
                    "fluctuation_depth": self._sample_uniform(mode_cfg["fluctuation_depth"]),
                    "frequency_hz": self._sample_uniform(mode_cfg["frequency_hz"]),
                    "min_multiplier": self._as_float(mode_cfg.get("min_multiplier", 0.1)),
                }
            )
            return recipe

        raise ValueError(f"Unsupported AGC mode: {mode}")

    def apply_recipe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        recipe: dict[str, Any] | None,
    ) -> np.ndarray:
        output = np.asarray(audio, dtype=np.float32).copy()
        if recipe is None:
            return output

        mode = recipe.get("mode", "none")
        if mode == "none":
            return output
        if mode == "sudden_spikes":
            return self._apply_sudden_spikes(output, sample_rate, recipe)
        if mode == "gradual_increase":
            return self._apply_gradual_increase(output, recipe)
        if mode == "gradual_decrease":
            return self._apply_gradual_decrease(output, recipe)
        if mode == "volume_fluctuation":
            return self._apply_volume_fluctuation(output, sample_rate, recipe)
        raise ValueError(f"Unsupported AGC mode: {mode}")

    def get_mode_description(self, mode: str) -> str:
        descriptions = {
            "none": "No augmentation - original audio preserved",
            "sudden_spikes": "Sudden volume spikes - random short-duration volume peaks",
            "gradual_increase": "Gradual increase - progressive volume increase from low to high",
            "gradual_decrease": "Gradual decrease - progressive volume decrease from high to low",
            "volume_fluctuation": "Volume fluctuation - wave-like volume variations",
        }
        return descriptions.get(mode, "Unknown augmentation mode")

    def _sample_mode(self) -> str:
        probabilities = self.config.get("mode_probabilities", {})
        ordered_modes = list(self.MODES)
        weights = [max(0.0, float(probabilities.get(mode, 0.0))) for mode in ordered_modes]
        total_weight = sum(weights)
        if total_weight <= 0.0:
            return "none"

        threshold = random.random() * total_weight
        cumulative = 0.0
        for mode, weight in zip(ordered_modes, weights):
            cumulative += weight
            if threshold <= cumulative:
                return mode
        return ordered_modes[-1]

    def _resolve_apply_probability(self) -> float:
        for key in ("likelihood", "probability", "apply_probability"):
            if key in self.config:
                return min(max(float(self.config[key]), 0.0), 1.0)

        probabilities = self.config.get("mode_probabilities", {})
        if "none" in probabilities:
            none_weight = max(0.0, float(probabilities.get("none", 0.0)))
            mode_weight = sum(max(0.0, float(probabilities.get(mode, 0.0))) for mode in self.MODES)
            total_weight = none_weight + mode_weight
            if total_weight <= 0.0:
                return 0.0
            return mode_weight / total_weight

        total_weight = sum(max(0.0, float(probabilities.get(mode, 0.0))) for mode in self.MODES)
        if total_weight <= 0.0:
            return 0.0
        return 1.0

    def _sample_spike_positions(
        self,
        audio: np.ndarray,
        sample_rate: int,
        spike_duration_sec: float,
        num_spikes: int,
        frame_length_sec: float,
        hop_length_sec: float,
        energy_percentile: float,
    ) -> list[float]:
        audio = np.asarray(audio, dtype=np.float32)
        frame_length = max(1, int(frame_length_sec * sample_rate))
        hop_length = max(1, int(hop_length_sec * sample_rate))

        if len(audio) < frame_length:
            duration = len(audio) / max(sample_rate, 1)
            center = max(0.0, (duration - spike_duration_sec) / 2.0)
            return [center]

        energy = []
        frame_starts = list(range(0, max(1, len(audio) - frame_length), hop_length))
        for start in frame_starts:
            frame = audio[start:start + frame_length]
            energy.append(float(np.sum(frame ** 2)))

        if not energy:
            return [0.0]

        energy = np.asarray(energy, dtype=np.float32)
        energy_times = np.asarray(frame_starts, dtype=np.float32) / float(sample_rate)
        energy_threshold = np.percentile(energy, energy_percentile)
        active_times = energy_times[energy > energy_threshold]

        spike_positions: list[float] = []
        if len(active_times) > 0:
            remaining = active_times.copy()
            while len(spike_positions) < num_spikes and len(remaining) > 0:
                selected = float(random.choice(remaining.tolist()))
                spike_positions.append(selected)
                remaining = remaining[np.abs(remaining - selected) > spike_duration_sec]
        else:
            duration = len(audio) / float(sample_rate)
            max_start = max(0.0, duration - spike_duration_sec)
            spike_positions = [
                random.uniform(0.0, max_start)
                for _ in range(max(1, num_spikes))
            ]

        if not spike_positions:
            spike_positions = [0.0]
        return spike_positions

    @staticmethod
    def _apply_sudden_spikes(
        audio: np.ndarray,
        sample_rate: int,
        recipe: dict[str, Any],
    ) -> np.ndarray:
        spike_intensity = float(recipe["spike_intensity"])
        spike_duration_sec = float(recipe["spike_duration_sec"])
        spike_positions_sec = recipe.get("spike_positions_sec", [0.0])
        spike_duration_samples = max(1, int(spike_duration_sec * sample_rate))

        for position_sec in spike_positions_sec:
            start_idx = max(0, int(float(position_sec) * sample_rate))
            end_idx = min(len(audio), start_idx + spike_duration_samples)
            if start_idx < len(audio):
                audio[start_idx:end_idx] *= spike_intensity
        return audio.astype(np.float32)

    @staticmethod
    def _apply_gradual_increase(audio: np.ndarray, recipe: dict[str, Any]) -> np.ndarray:
        start_multiplier = float(recipe["start_multiplier"])
        end_multiplier = float(recipe["end_multiplier"])
        x = np.linspace(-3.0, 3.0, len(audio), dtype=np.float32)
        sigmoid_curve = 1.0 / (1.0 + np.exp(-x))
        volume_curve = start_multiplier + (end_multiplier - start_multiplier) * sigmoid_curve
        audio *= volume_curve.astype(np.float32)
        return audio.astype(np.float32)

    @staticmethod
    def _apply_gradual_decrease(audio: np.ndarray, recipe: dict[str, Any]) -> np.ndarray:
        start_multiplier = float(recipe["start_multiplier"])
        end_multiplier = float(recipe["end_multiplier"])
        x = np.linspace(0.0, 4.0, len(audio), dtype=np.float32)
        exp_decay = np.exp(-x)
        volume_curve = end_multiplier + (start_multiplier - end_multiplier) * exp_decay
        audio *= volume_curve.astype(np.float32)
        return audio.astype(np.float32)

    @staticmethod
    def _apply_volume_fluctuation(
        audio: np.ndarray,
        sample_rate: int,
        recipe: dict[str, Any],
    ) -> np.ndarray:
        base_multiplier = float(recipe.get("base_multiplier", 1.0))
        fluctuation_depth = float(recipe["fluctuation_depth"])
        frequency_hz = float(recipe["frequency_hz"])
        min_multiplier = float(recipe.get("min_multiplier", 0.1))
        duration = len(audio) / max(sample_rate, 1)
        t = np.linspace(
            0.0,
            2.0 * np.pi * frequency_hz * duration,
            len(audio),
            dtype=np.float32,
        )
        sine_wave = np.sin(t)
        volume_curve = np.maximum(base_multiplier + fluctuation_depth * sine_wave, min_multiplier)
        audio *= volume_curve.astype(np.float32)
        return audio.astype(np.float32)

    @staticmethod
    def _sample_uniform(values: Any) -> float:
        if isinstance(values, (list, tuple)):
            return float(random.uniform(float(values[0]), float(values[1])))
        return float(values)

    @staticmethod
    def _sample_int(values: Any) -> int:
        if isinstance(values, (list, tuple)):
            return int(random.randint(int(values[0]), int(values[1])))
        return int(values)

    @staticmethod
    def _as_float(value: Any) -> float:
        return float(value)

    @staticmethod
    def _deep_update(target: dict[str, Any], source: dict[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                AudioAugmentation._deep_update(target[key], value)
            else:
                target[key] = copy.deepcopy(value)
