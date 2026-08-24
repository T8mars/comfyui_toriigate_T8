# comfyui_toriigate_T8

[Chinese](README.md) | [English](README_EN.md)

This is the T8 edition of the ToriiGate-0.5 custom node for ComfyUI. It keeps
the original Transformers node and adds a direct local GGUF mode through
`llama-cpp-python`, so you do not need to start `llama-server` manually. The
node can scan and load local models from `ComfyUI/models/LLM`.

Based on:

- Original custom node: [litch230/comfyui_toriigate](https://github.com/litch230/comfyui_toriigate)
- Original model: [Minthy/ToriiGate-0.5](https://huggingface.co/Minthy/ToriiGate-0.5)
- GGUF model: [DraconicDragon/ToriiGate-0.5-GGUF](https://huggingface.co/DraconicDragon/ToriiGate-0.5-GGUF)

## Main Changes

- `ToriiGate Llama.cpp Vision Generate` uses `local_gguf` by default.
- The node automatically scans `.gguf` files under `ComfyUI/models/LLM`.
- Regular GGUF models and `mmproj` vision projection models are listed in
  separate dropdowns.
- Zero-byte GGUF placeholder files are ignored, so unfinished model downloads
  do not appear in the dropdowns.
- The default preferred files are `ToriiGate-0.5-Q8_0.gguf` and
  `ToriiGate-0.5-Q8_0.mmproj.gguf`.
- ComfyUI Nodes 2.0 dropdowns, toggles, and widget setting persistence are
  supported.
- The external OpenAI-compatible `llama-server` API mode is still available by
  switching the runtime to `api_server`.
- The undefined `actual_temperature` issue in the text API node is fixed.

## Installation

Clone the repository into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/T8mars/comfyui_toriigate_T8.git
```

Restart ComfyUI after installing or updating.

You can also search for this package in ComfyUI Manager / Registry:

```text
toriigate-t8
```

## Model Location

Put the GGUF files in:

```text
ComfyUI/models/LLM/
```

Recommended default filenames:

```text
ComfyUI/models/LLM/ToriiGate-0.5-Q8_0.gguf
ComfyUI/models/LLM/ToriiGate-0.5-Q8_0.mmproj.gguf
```

Model download:

- Quark Cloud Drive: [https://pan.quark.cn/s/cabaa25e75e5](https://pan.quark.cn/s/cabaa25e75e5)

The node recursively scans `ComfyUI/models/LLM`:

- `local_model_path`: lists `.gguf` files whose filename does not contain
  `mmproj`.
- `local_mmproj_path`: lists `.gguf` files whose filename contains `mmproj`.

If the two ToriiGate files above exist, they are moved to the top of their
dropdowns automatically.

## Nodes

### ToriiGate Grounding Builder

Builds prompt text in ToriiGate's expected format. It supports common official
formats such as `long_thoughts_v2`, `json`, `short`, comic formats, and others.

### ToriiGate Llama.cpp Vision Generate

The recommended GGUF image captioning node.

Common parameters:

- `runtime`: defaults to `local_gguf`, which loads local GGUF files directly
  inside ComfyUI. Use `api_server` for an external `llama-server`.
- `local_model_path`: the main GGUF model scanned from `ComfyUI/models/LLM`.
- `local_mmproj_path`: the vision projection GGUF scanned from
  `ComfyUI/models/LLM`.
- `chat_handler`: `auto` is recommended. It tries available Qwen vision
  handlers first.
- `keep_model_alive`: recommended for repeated generations. When disabled, the
  local model is released after each run.
- `n_gpu_layers`: defaults to `-1`, asking llama.cpp to offload as many layers
  to GPU as possible.
- `n_ctx`: context length, default `8192`.
- `max_new_tokens`: default `1024`, suitable for complete `long_thoughts`
  prompts. The frontend remembers manual changes so the value does not fall
  back to `64` after running or switching tabs.

### ToriiGate Llama.cpp Text Generate

A helper text generation node. It also supports `local_gguf` and automatically
lists local GGUF models from `ComfyUI/models/LLM`.

### ToriiGate Captioner

The original Transformers/PyTorch local node. It loads the original Hugging
Face model format and does not support GGUF.

## Local GGUF Mode

The default mode is:

```text
runtime = local_gguf
```

Default loaded files:

```text
models/LLM/ToriiGate-0.5-Q8_0.gguf
models/LLM/ToriiGate-0.5-Q8_0.mmproj.gguf
```

These paths are relative to the ComfyUI root directory:

```text
<ComfyUI>/models/LLM/ToriiGate-0.5-Q8_0.gguf
<ComfyUI>/models/LLM/ToriiGate-0.5-Q8_0.mmproj.gguf
```

Local mode requires a recent `llama-cpp-python` in the same Python environment
that starts ComfyUI, with Qwen vision/mmproj support.

Check your environment with:

```bash
python -c "import llama_cpp, llama_cpp.llama_chat_format as f; print(llama_cpp.__version__); print(hasattr(f, 'Qwen3VLChatHandler'))"
```

If the second line prints `True`, local vision GGUF mode should be available.

## External API Mode

If you prefer to keep using a separately started `llama-server`, set the node
runtime to:

```text
api_server
```

Example launch command:

```cmd
llama-server.exe ^
  --model ToriiGate-0.5-Q8_0.gguf ^
  --mmproj ToriiGate-0.5-Q8_0.mmproj.gguf ^
  --port 8080 ^
  -b 2048 -ub 1024 -fa on -fit on -fitt 1024 -ngl 999
```

Set `server_url` in the node to:

```text
http://127.0.0.1:8080
```

API mode sends requests to:

```text
http://127.0.0.1:8080/v1/chat/completions
```

If your service does not expose this OpenAI-compatible endpoint, you will get
HTTP 404. In that case, use the default `local_gguf` mode instead.

## Python Dependencies

The original Transformers node uses:

```bash
pip install -r requirements.txt
```

Local GGUF mode requires `llama-cpp-python`. Installation differs by platform,
CUDA version, and backend. Many ComfyUI bundles already include it. If the
Python environment that starts ComfyUI cannot `import llama_cpp`, install
`llama-cpp-python` into that same Python environment.

Choose the wheel that matches your CUDA / platform:

- llama-cpp-python wheels: [https://github.com/JamePeng/llama-cpp-python/releases](https://github.com/JamePeng/llama-cpp-python/releases)

`requirements.txt` only keeps the common node dependencies. It does not force a
specific `llama-cpp-python` version or backend.

## FAQ

### The node still shows old parameters or no model dropdowns

Restart ComfyUI. Node inputs are generated when ComfyUI loads custom nodes.

If your browser cached an old frontend script, hard refresh the ComfyUI page
after restarting.

### Dropdowns or toggles cannot be changed in Nodes 2.0

Update to the latest version of this repository, restart ComfyUI, and hard
refresh the browser. The newer frontend script avoids repeatedly overwriting
dropdowns and toggles during drawing. It only repairs invalid values during
restore, save, and queue operations, and persists valid settings into workflow
node properties.

### `/v1/chat/completions` returns HTTP 404

This means the node is using `api_server`, but the external service does not
provide an OpenAI-compatible chat endpoint. Switch back to `local_gguf`, or
start a newer `llama-server` that supports this endpoint.

### Local models are not found

Make sure the files are under:

```text
ComfyUI/models/LLM/
```

Restart ComfyUI after copying model files so the dropdowns are regenerated.

If a model file is 0 bytes, it is usually a manifest placeholder created by a
downloader before the real model has finished downloading. The node ignores
these placeholders. Download the full `.gguf` files again and restart ComfyUI.

### `llama_cpp` is not installed

Install `llama-cpp-python` into the Python environment that starts ComfyUI, then
restart ComfyUI.

### Wrong mmproj selected

The main model and mmproj file must match. The default ToriiGate Q8 model should
use:

```text
models/LLM/ToriiGate-0.5-Q8_0.mmproj.gguf
```

## Use Cases

ToriiGate-0.5 is useful for reverse captioning anime, illustrations, and digital
art; dataset captioning; tag organization; and prompt helper workflows inside
ComfyUI.
