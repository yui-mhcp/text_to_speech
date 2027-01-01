# :yum: CHANGELOG :yum:

This file tracks the major updates of the [text_to_speech](https://github.com/yui-mhcp/text_to_speech) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v1.3.0] - 01/01/2027 - New Year update ! :yum:

The pretrained models are finally published, vocoder included !

### Major updates

- The default models (`pretrained_tacotron2`, `sv2tts_siwis_v3` and `WaveGlow`) are now published on [Hugging Face](https://huggingface.co/yui-mhcp), and automatically downloaded at their first use ! :yum: The previous models (Google Drive) are now considered as legacy
- The speaker encoder of `sv2tts_siwis_v3` is published too ([audio_encoder_256_mel_lstm](https://huggingface.co/yui-mhcp/audio_encoder_256_mel_lstm)), and can be used with the [encoders](https://github.com/yui-mhcp/encoders) project

### Minor updates

- `huggingface_hub` is now a dependency of the project
- `SV2TTSTacotron2.embed_dataset` has been removed, as it was not working anymore
- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md))

## [v1.2.0] - 25/12/2026 - Christmas update ! :yum:

Minor release, synced with the shared foundation !

### Major updates

- This repository becomes a **read-only copy** of [companion](https://github.com/yui-mhcp/companion), the new main repository of the `yui-mhcp` projects. It keeps its own documentation and notebooks, but the issues and pull requests are now welcome in [companion](https://github.com/yui-mhcp/companion/issues) !
- **[BREAKING CHANGE]** The runtimes have moved from `utils/keras/runtimes` to the new `runtimes` module, at the root of the project : replace `from utils.keras import build_runtime` by `from runtimes import build_runtime`
- **[BREAKING CHANGE]** The legacy TensorRT-LLM engines have been removed (`runtime = 'trt_llm'`, `CustomModelRunnerCpp` and the `BERT` runtime) : use the `LLM API` instead (`runtime = 'trt_llm_api'`)

### Minor updates

- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) : new `llama_cpp` runtime, better pdf parsing, new `Tokenizer.escape_special_tokens` and new tests
- The [installation guide](INSTALLATION.md) has been updated : `llama.cpp` section, and `tensorrt_llm 1.4.0rc6` with `torch 2.15`

## [v1.1.0] - 01/11/2026 - November update ! :yum:

Minor release, synced with the shared foundation (no major change in the TTS models).

### Major updates

- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) : new `image_augmentation` module, `Tokenizer` support of `transformers 5`, new `TensorRTLLMAPIRuntime` (TensorRT-LLM `LLM API`), new append-only `JSONLDatabase`, `keras 3.16` compatibility and an extended test suite

### Minor updates

- `keras 3.16` compatibility of the shared `architectures` : the RNN masking is explicitly re-enabled (`enable_rnn_masking`), `backend_rnn` resolves the moved `keras.src.backend.rnn` module, and the masks are handled through `get_keras_mask` / `set_keras_mask` instead of the private `_keras_mask` attribute
- `Tacotron2` has been updated accordingly (`get_keras_mask` / `set_keras_mask`, `backend_rnn`)

### Bugs fixed

- `pip install -e .` works again with the recent `setuptools` versions : the `License ::` classifier, superseded by the PEP 639 `license` expression (`AGPL-3.0-or-later`), has been removed from the `pyproject.toml`

## [v1.0.0] - 21/07/2026 - Major refactoring release ! :yum:

First tagged release (`v1.0.0`) following a large refactoring of the Text-To-Speech stack, now built on top of the refactored `BaseModel` foundation (see the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) and the shared `utils` / `loggers` socle (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md)) !

### Major updates

- The installation now relies on `pyproject.toml` instead of `requirements.txt` : install with `pip install -e .` and pick a keras backend extra (`tf` or `torch`). Unlike the socle projects, the **audio** and **text** stacks are core to TTS and ship in the base install (no extra needed)
- The backend is no longer hard-coded : it is selected at runtime through the `KERAS_BACKEND` environment variable, and the base install ships no backend
- The test suite has been migrated to `pytest`, mirroring the `utils` / `loggers` and model tree, with auto-skipped markers (`tensorflow`, `torch`, `keras`, `cv2`, `gpu`, `slow`, ...)
- The minimum supported Python is now `3.12` (backend wheels), and the version is single-sourced in `__version__`
- **[BREAKING CHANGE]** the model interfaces have been fully restructured : the old `models/interfaces/base_*_model.py` classes are gone. `BaseModel` now lives in `models/core/base_model.py` and is composed from small, reusable **mixins** in `models/core/mixins/` (`audio`, `image`, `text`, `classification`, `processing`, `checkpoint`, `training`)
- **[BREAKING CHANGE]** model-core internals (saving / loading, legacy migration, description) have moved to `models/core/utils/{saving, migration, describe}.py`
- **[BREAKING CHANGE]** the stale `models/encoder` reference has been removed ; the speaker encoder used by `SV2TTS` lives in the dedicated [encoders](https://github.com/yui-mhcp/encoders) project

### Minor updates

- `models/tts` keeps the three synthesizer / vocoder classes : `Tacotron2`, `SV2TTSTacotron2` and `WaveGlow` (both pytorch and tensorflow weights), exposed through the `tts` and `stream` entry-points
- The dynamic decoder used at inference has been optimized and updated to be `Keras 3` compatible
- `architectures` keeps the TTS-specific `tacotron2_arch` / `waveglow_arch`, the custom `layers` (`location_sensitive_attention`, `concat_embedding`, `invertible_conv`, `custom_rnn_dropout_cell`, ...) and the shared transformer architectures (`bart`, `bert`, `gpt2`, `mistral`, `t5`, `whisper`, ...)
- `custom_train_objects` cleanup : TTS / speaker-encoder losses (`tacotron_loss`, `ctc_loss`, `text_loss`), generators (`file_cache_generator`, `ge2e_generator`), callbacks, metrics and optimizers
- The `text_to_speech.ipynb` notebook has been reworked around the new `models.tts.tts` / `stream` interface
