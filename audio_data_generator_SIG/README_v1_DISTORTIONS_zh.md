# V1 失真说明（中文）

本文档说明当前 `synthesizer_config_v1.yaml` 配合 `generate_data.py` 时的实际行为。

重点：

1. 一个字段是否生效，主要看 `enabled` 和 `likelihood`。
2. 真实执行顺序由 `generate_data.py` 和 `distorter.py` 决定，不完全等于 YAML 书写顺序。
3. `v1` 是比 `v0` 更强的失真 preset，但它不是 basebend 专用配置。

## V1 概览

`v1` 默认生成 `triplet` 数据：

```text
content      干净内容语音
style_clean  干净风格语音
style        使用同一 recipe 失真的 style_clean
target       使用同一 recipe 失真的 content
```

主要增强 / 失真类别：

- noise mixing：真实背景噪声、可选高斯噪声、late noise
- level dynamics：nearend gain、pre-AGC、AGC expander / gain
- bandwidth：mic bandpass、DAC high/low-pass、prepro resampling
- mic / room：Freeverb、bad mic EQ、外部 RIR
- degradation：bit-depth、hard limit、postclip gain、output clipping
- codec / transmission：Codec2、GSM
- extra effects：phaser、tanh distortion

## 关键规则

- `datagen_runtime.bg_prob` 会在运行时写入 `onlinesynth_nearend_prop_noisy`，控制真实背景噪声概率。
- `style` 和 `target` 共用同一套 recipe；pre-AGC 的 spike 位置也会复用。
- `num_applications` 当前没有实际限制“只采样一个失真”。
- `dac_highpass_cutoff_hz` 和 `dac_lowpass_cutoff_hz` 会被采样，但在 `generate_data.py` 中移到最终 shared bandwidth stage，而不是留在 `Distorter` 内部执行。
- `agc_expand_ratio` 一旦命中，会强制生成一个 `agc_gain_db`，并在随机 gain 基础上额外加 `+6 dB`。
- `gsm_transmission_enabled` 一旦命中，会删除 `prepro_sample_rate_hz`，避免和 GSM 的重采样重复。
- 如果 late noise 和 GSM 同时命中，GSM 会延后到 late noise 之后执行。
- 如果 late noise 和 Codec2 同时命中，late noise 后会额外做一次 `8 kHz -> 原采样率` 的 resample round trip。
- `Distorter` 最后始终追加 `final_hardlimit`。
- `v1` 没有配置 `onlinesynth_final_bandwidth_filter`，所以最终 shared bandwidth stage 使用普通 IIR bandwidth filter。

## 当前执行顺序

1. 采样 clean chunk。
2. 可选：`onlinesynth_pre_agc`
3. 可选：`onlinesynth_nearend_apply_gain_change`
4. 可选：early background noise，如果该 noisy sample 没有选择 late noise。
5. 可选：`onlinesynth_nearend_normalize_volume`。当前 `v1` 没有配置，所以默认不做。
6. 执行 `Distorter`：room / mic、bit-depth、AGC、preprocessing、extra effects、GSM 等。
7. 可选：Codec2 encode/decode round trip。
8. 可选：late background noise。
9. 可选：late-noise 下的 Codec2 resample round trip / deferred GSM。
10. 执行最终 shared bandwidth filter。
11. 可选：output clipping。
12. 写出 `PCM_16` wav。

## Runtime 设置

当前 `synthesizer_config_v1.yaml` 的 runtime 默认值：

| 名称 | 当前值 | 说明 |
|---|---:|---|
| `dataset_mode` | 未写，默认 `triplet` | 输出 `content/style_clean/style/target` |
| `pure_noise_samples` | 未写，默认 `0` | `v1` 默认不额外生成 pure-noise pairs |
| `sr` | `24000` | 输出采样率 |
| `chunk_sec` | `5.0` | 每个样本长度 |
| `val_num` | `100` | 验证集源文件数 |
| `nj` | `32` | worker 数 |
| `seed` | `42` | 随机种子 |
| `bg_prob` | `0.8` | 真实背景噪声概率 |
| `bg_weight_dir` | `basebend_real` | 偏好的噪声池 |
| `bg_weight_prob` | `0.3` | 命中噪声时，30% 从偏好噪声池采样 |
| `rir_prob` | `0.1` | 外部 RIR 概率 |

## Nearend / Noise

| 名称 | 当前配置 | 状态 | 作用 |
|---|---:|---|---|
| `datagen_runtime.bg_prob` | `0.8` | 开启 | 真实背景噪声混合概率，运行时写入 `onlinesynth_nearend_prop_noisy`。 |
| `onlinesynth_nearend_snr_interval` | `[-8, 25]` | 开启 | 背景噪声与语音混合的 SNR 范围。 |
| `onlinesynth_nearend_prop_add_gaussian_ne_noise` | `0.2` | 开启 | 在真实噪声上额外叠加高斯噪声。 |
| `onlinesynth_nearend_gaussian_length_ratio_interval` | `[0.2, 1.0]` | 开启 | 高斯噪声覆盖 chunk 的比例。 |
| `onlinesynth_nearend_prop_late_noise` | `0.7` | 开启 | 命中 noise 后，70% 概率把噪声放到 distortion / codec 之后。 |
| `onlinesynth_nearend_apply_gain_change` | `0.1` | 开启 | 对一段近端语音做随机增益变化。 |
| `onlinesynth_nearend_normalize_volume` | 未配置 | 关闭 | 当前 `v1` 默认不做 nearend loudness normalization。 |

## Pre-AGC

| 名称 | 当前配置 | 状态 | 作用 |
|---|---:|---|---|
| `onlinesynth_pre_agc.enabled` | `True` | 开启 | 前置 loudness-shape augmentation。 |
| `onlinesynth_pre_agc.likelihood` | `0.4` | 开启 | 40% 概率应用一种 pre-AGC 模式。 |
| `sudden_spikes` | `0.15` | 开启 | 短时音量 spike，位置偏向高能量帧。 |
| `gradual_increase` | `0.1` | 开启 | 音量逐渐增大。 |
| `gradual_decrease` | `0.1` | 开启 | 音量逐渐减小。 |
| `volume_fluctuation` | `0.05` | 开启 | 正弦式音量波动。 |

这些 mode 概率是 mode sampling 的权重；是否应用 pre-AGC 先由 `likelihood=0.4` 决定。

## Codec / Output

| 名称 | 当前配置 | 状态 | 作用 |
|---|---:|---|---|
| `onlinesynth_codec2.enabled` | `True` | 开启 | 允许 Codec2 encode/decode。 |
| `onlinesynth_codec2.likelihood` | `0.4` | 开启 | 40% 概率执行 Codec2 round trip。 |
| `onlinesynth_codec2.modes` | `3200/450/2400/1600/1400/1300/1200/700C` | 开启 | 按权重采样 Codec2 mode。 |
| `onlinesynth_output_clipping.enabled` | `true` | 开启 | 允许输出削顶。 |
| `onlinesynth_output_clipping.likelihood` | `0.3` | 开启 | 30% 概率按 `[0.6, 1.0]` 阈值 clip。 |

## Bandwidth

| 名称 | 当前配置 | 状态 | 作用 |
|---|---:|---|---|
| `mic_bandpass` | `p=0.7`, low `[10, 400]`, high `[2000, 4000]` | 开启 | 采样一个带通约束，最终在 shared bandwidth stage 执行。 |
| `dac_highpass_cutoff_hz` | `[10, 300]`, `p=0.7` | 开启 | 采样高通约束，最终在 shared bandwidth stage 执行。 |
| `dac_lowpass_cutoff_hz` | `[3000, 5000]`, `p=0.7` | 开启 | 采样低通约束，最终在 shared bandwidth stage 执行。 |
| `prepro_sample_rate_hz` | `[3000, 16000]`, `p=0.2` | 开启 | `Distorter` 中执行重采样，同时影响最终 highcut 约束。 |

最终 bandwidth 会合并多个约束：

- lowcut 取 `mic_bandpass.low_freq` 和 `dac_highpass_cutoff_hz` 中更高的值
- highcut 取 `mic_bandpass.high_freq`、`dac_lowpass_cutoff_hz`、`0.95 * prepro_sample_rate_hz / 2` 中更低的值

## Distorter 阶段

| 名称 | 当前配置 | 状态 | 作用 |
|---|---:|---|---|
| `speaker_gain_delta_db` | `[-10, 10]`, `p=0.0` | 关闭 | 整体 speaker gain 当前不采样。 |
| `room_freeverb_room_size` | `[0.01, 0.3]`, `p=0.2` | 开启 | 人工混响。 |
| `room_freeverb_room_size_mix` | `[0.3, 0.6]` | 条件开启 | Freeverb 命中时采样 wet / dry mix。 |
| `room_bad_mic_response` | `p=0.5` | 开启 | 随机 bad mic response，由 shelf EQ 和 peak/notch 组成。 |
| `room_bad_mic_params.low_shelf_hz` | `[50, 700]` | 开启 | 低频 shelf 频率。 |
| `room_bad_mic_params.low_shelf_db` | `[-12, 12]` | 开启 | 低频 shelf 增益。 |
| `room_bad_mic_params.high_shelf_hz` | `[2000, 6000]` | 开启 | 高频 shelf 频率。 |
| `room_bad_mic_params.high_shelf_db` | `[-12, 12]` | 开启 | 高频 shelf 增益。 |
| `room_bad_mic_params.peak_count` | `[0, 7]` | 开启 | 随机 peak/notch 数量。 |
| `room_bad_mic_params.peak_hz` | `[300, 4000]` | 开启 | peak/notch 中心频率。 |
| `room_bad_mic_params.peak_db` | `[-6, 6]` | 开启 | peak/notch 增益。 |
| `allow_rir_and_generated` | `true` | 开启 | bad mic response 和外部 RIR 允许同时存在。 |
| `room_mic_impulse_response_file` | 动态注入，`p=0.1` | 条件开启 | `rir_dir` 有文件时，由 `generate_data.py` 注入外部 RIR。 |
| `dac_bitdepth` | `[6, 12]`, `p=0.3` | 开启 | Bitcrush / 位深压缩。 |
| `agc_expand_ratio` | `[1.0, 2.4]`, `p=0.4` | 开启 | `NoiseGate` 式 expander。 |
| `agc_expand_ratio_mix` | `[-10.0, 0.01]` | 条件开启 | 实际作为 `NoiseGate` threshold。 |
| `agc_gain_db` | `[5, 20]`, `p=0.1` | 开启 | AGC gain；如果 expander 命中，会强制采样并额外 `+6 dB`。 |
| `prepro_hardlimit_enabled` | `p=0.3` | 开启 | 预处理削顶。 |
| `prepro_postclip_gain_db` | `[-5, 0]`, `p=0.25` | 开启 | 削顶后的 gain。 |
| `prepro_or_gsm_resample_quality` | 4 种 quality, `p=1.0` | 开启 | 给 prepro resample 或 GSM 使用。 |
| `extra_phaser_rate_hz` | `[100, 500]`, `p=0.05` | 开启 | Phaser / comb-like coloration。 |
| `extra_tanh_distortion_drive_db` | `[2, 10]`, `p=0.05` | 开启 | 非线性饱和 / distortion。 |
| `microaug_shift_ms` | `[0.0, 2.0 / 16000.0]`, `p=0.0` | 关闭 | 微小时移当前不采样。 |
| `gsm_transmission_enabled` | `p=0.3` | 开启 | GSM full-rate compression。 |
| `final_hardlimit` | 固定开启 | 开启 | `Distorter` 内部最后一步始终追加。 |

## 当前明确关闭或不存在的项

- `speaker_gain_delta_db`: `likelihood=0.0`
- `microaug_shift_ms`: `likelihood=0.0`
- `onlinesynth_nearend_normalize_volume`: 当前 `v1` 未配置
- `onlinesynth_final_bandwidth_filter`: 当前 `v1` 未配置
- `room_random_peak_eq`: 当前 `v1` 未配置，代码也不会作为独立模块处理
- `extra_linear_high_rolloff`: 当前 `v1` 未配置，代码也不会作为独立模块处理

## 频率相关模块区别

| 名称 | 作用特点 |
|---|---|
| `mic_bandpass` | 明确带通约束，控制低频和高频边界。 |
| `room_bad_mic_response` | 随机 shelf + peak/notch EQ，更像麦克风染色。 |
| `dac_highpass_cutoff_hz` | 高通约束，被移到最终 bandwidth stage。 |
| `dac_lowpass_cutoff_hz` | 低通约束，被移到最终 bandwidth stage。 |
| `prepro_sample_rate_hz` | 实际重采样，同时限制最终 highcut。 |
| `Codec2` | 低码率语音编码痕迹。 |
| `GSM` | GSM full-rate 传输压缩，带宽限制和 codec artifact 都会出现。 |
