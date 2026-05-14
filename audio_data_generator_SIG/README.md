# Audio Data Generator SIG

SIG `demo_synthesizer`-style dataset generator for speech distortion and enhancement experiments.

The generator samples clean speech chunks, applies a shared distortion recipe, and writes either:

- NST-style triplets: `content/style_clean/style/target`
- paired data: `clean/noisy`
- optional pure-noise pairs in `paired` mode, with silent `clean`

The command-line default config is `synthesizer_config_v0.yaml`. Other YAML files are presets:

- `synthesizer_config_v1.yaml`: stronger local distortion preset
- `synthesizer_config-basebend.yaml`: baseband paired-data preset
- `synthesizer_config-libri-basebend.yaml`: Libri-style baseband preset
- `synthesizer_config_general_v0.yaml`: general-purpose v0-style preset

`run.sh` is just a cluster convenience script and may point at a specific preset. For reproducible runs, pass `--sig_config` explicitly.

## Data Requirements

- `fg_dir`: one or more clean speech directories
- `bg_dir`: optional background-noise directories
- `rir_dir`: optional RIR wav directories for external convolution RIR
- `output_dir`: output dataset directory

These can be set under `datagen_runtime` in the YAML or overridden from the CLI.

## Installation

The Python dependencies are:

```bash
pip install numpy scipy soundfile librosa PyYAML tqdm pedalboard
```

If your checkout has a `requirements.txt`, this is equivalent:

```bash
pip install -r requirements.txt
```

Codec2 augmentation also requires built `c2enc` and `c2dec` binaries. The path is configured by `onlinesynth_codec2.build_dir`.

## Usage

Run with the default YAML:

```bash
python generate_data.py
```

Run with an explicit preset:

```bash
python generate_data.py \
    --sig_config synthesizer_config_v1.yaml
```

Override runtime paths without editing YAML:

```bash
python generate_data.py \
    --sig_config synthesizer_config_v0.yaml \
    --fg_dir /path/to/clean_audio \
    --bg_dir /path/to/noise_a /path/to/noise_b \
    --output_dir /path/to/output
```

Generate paired `clean/noisy` data:

```bash
python generate_data.py \
    --dataset_mode paired \
    --sig_config synthesizer_config_v0.yaml
```

Generate extra pure-noise pairs in `paired` mode:

```bash
python generate_data.py \
    --dataset_mode paired \
    --pure_noise_samples 200 \
    --sig_config synthesizer_config_v0.yaml
```

Generate only a test split:

```bash
python generate_data.py \
    --test_mode \
    --sig_config synthesizer_config_v0.yaml
```

## Runtime Settings

If a CLI option is omitted, `generate_data.py` falls back to `datagen_runtime` in the selected YAML, then to code defaults where available.

| Setting | Default source | Meaning |
| --- | --- | --- |
| `fg_dir` / `--fg_dir` | YAML required | Clean speech input directories |
| `bg_dir` / `--bg_dir` | YAML or empty | Background-noise directories |
| `rir_dir` / `--rir_dir` | YAML or empty | RIR directories |
| `output_dir` / `--output_dir` | YAML required | Output dataset directory |
| `dataset_mode` / `--dataset_mode` | YAML or `triplet` | `triplet` or `paired` |
| `pure_noise_samples` / `--pure_noise_samples` | YAML or `0` | Extra pure-noise pairs; only valid in `paired` mode |
| `sr` / `--sr` | YAML or `24000` | Output sample rate |
| `chunk_sec` / `--chunk_sec` | YAML or `5.0` | Chunk duration |
| `val_num` / `--val_num` | YAML or `100` | Number of validation source files |
| `nj` / `--nj` | YAML or `1` | Worker processes |
| `seed` / `--seed` | YAML or `42` | Random seed |
| `bg_prob` / `--bg_prob` | YAML or unchanged | Probability of adding real background noise |
| `rir_prob` / `--rir_prob` | YAML or `0.5` | Probability of external RIR when RIR files exist |
| `bg_weight_dir` / `--bg_weight_dir` | YAML or none | Preferred noise directory |
| `bg_weight_prob` / `--bg_weight_prob` | YAML or `0.0` | Conditional share sampled from `bg_weight_dir` |
| `max_samples` / `--max_samples` | YAML or none | Global example cap |
| `progress_log` / `--progress_log` | `<output_dir>/log.txt` | Periodic progress log |

If no noise files are found, background-noise mixing is disabled automatically. If `pure_noise_samples > 0`, noise files are required.

## Output Layout

`triplet` mode:

```text
output_dir/
├── train/
│   ├── content/
│   ├── style_clean/
│   ├── style/
│   └── target/
├── val/
│   ├── content/
│   ├── style_clean/
│   ├── style/
│   └── target/
└── test/                 # only with --test_mode
    ├── content/
    ├── style_clean/
    ├── style/
    └── target/
```

`paired` mode:

```text
output_dir/
├── train/
│   ├── clean/
│   └── noisy/
├── val/
│   ├── clean/
│   └── noisy/
└── test/                 # only with --test_mode
    ├── clean/
    └── noisy/
```

Generated metadata:

- `metadata.json` / `metadata_test.json`: file paths and sampled recipes
- `config.json` / `config_test.json`: dataset paths and runtime settings
- `used_config.yaml` / `used_config_test.yaml`: resolved YAML plus runtime overrides
- `log.txt`: periodic progress snapshots

## Distortion Pipeline

Each generated example samples one recipe and applies it consistently. In `triplet` mode, `style` and `target` share the same recipe; in `paired` mode, `clean` and `noisy` are the clean input and its distorted output.

Current execution order:

1. Optional pre-AGC loudness-shape augmentation
2. Optional nearend gain change
3. Optional early background-noise mix
4. Optional nearend loudness normalization, if the YAML defines `onlinesynth_nearend_normalize_volume`
5. Pedalboard `Distorter` chain
6. Optional Codec2 encode/decode round trip
7. Optional late background-noise mix
8. Optional late-noise Codec2 resample round trip and deferred GSM
9. Final shared bandwidth stage
10. Optional output clipping
11. Final clamp and `PCM_16` write

The final shared bandwidth stage combines sampled bandwidth constraints from:

- `mic_bandpass`
- `dac_highpass_cutoff_hz`
- `dac_lowpass_cutoff_hz`
- `prepro_sample_rate_hz`

By default this uses a normal IIR bandwidth filter. Presets can enable `onlinesynth_final_bandwidth_filter.profile: basebend_strict` for a stricter baseband filter.

## Noise Sampling

Real background noise is controlled by `datagen_runtime.bg_prob` or `--bg_prob`. When enabled, the sampled noise file can be drawn uniformly from all `bg_dir` files, or from a preferred pool:

- `bg_weight_dir`: preferred noise directory
- `bg_weight_prob`: conditional probability of drawing from that preferred pool

The sampled noise is mixed at a random SNR from `onlinesynth_nearend_snr_interval`.

Optional noise details:

- `onlinesynth_nearend_prop_add_gaussian_ne_noise`: add Gaussian noise into the noise bed
- `onlinesynth_nearend_gaussian_length_ratio_interval`: duration ratio for Gaussian noise
- `onlinesynth_nearend_prop_late_noise`: add noise after distortion / codec instead of before it

## Default Preset Summary

`synthesizer_config_v0.yaml` is the command-line default. At the time of writing, its main distortion settings are:

| Group | v0 setting |
| --- | --- |
| Noise | `bg_prob=0.8`, SNR `[-5, 25]`, Gaussian noise `0.2`, late noise `0.7` |
| Gain | nearend gain change `0.4` |
| Pre-AGC | disabled by default, config kept for optional use |
| Codec2 | disabled by default, config kept for optional use |
| Output clipping | `0.2`, threshold `[0.6, 1.0]` |
| Mic bandpass | `0.7`, low `[10, 400]`, high `[2000, 4000]` |
| Room / mic | Freeverb `0.2`, bad mic response `0.5`, optional external RIR |
| ADC / frontend | high-pass `0.7`, low-pass `0.7`, bit-depth `0.5` |
| AGC | expander `0.4`, gain `0.1` |
| Preprocessing | hard limit `0.25`, postclip gain `0.25`, resample `0.2` |
| Extra effects | phaser `0.05`, tanh distortion `0.05`, micro-shift disabled |
| Transmission | GSM `0.2` |

`synthesizer_config_v1.yaml` is documented separately in `README_v1_DISTORTIONS_zh.md`.
