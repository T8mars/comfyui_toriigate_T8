# comfyui_toriigate_T8 Agent Runbook

本文件给后续协作 agent 使用。进入本仓库做代码、调试、UI、发布或文档任务时，先读本文件，再读 `README.md`、`nodes_api.py`、`nodes.py`、`js/` 下的前端脚本。

## 项目定位

- 这是 `T8mars/comfyui_toriigate_T8`，基于 `litch230/comfyui_toriigate` 改造。
- 目标是让 ToriiGate-0.5 在 ComfyUI 中优先通过本地 GGUF 运行。
- 默认推荐节点是 `ToriiGate Llama.cpp Vision Generate`，默认运行模式是 `local_gguf`。
- 外部 `llama-server` 模式仍保留为 `api_server`，但不是默认主路径。
- 原始 `ToriiGate Captioner` Transformers/PyTorch 节点保留，但不是当前 T8 主推路径。

## 仓库边界

- 当前仓库目录：`F:\AI-T8-video-onekey\ComfyUI\custom_nodes\comfyui_toriigate`
- 远端仓库：`https://github.com/T8mars/comfyui_toriigate_T8.git`
- 主分支：`main`
- Comfy Registry 包名：`toriigate-t8`
- Comfy Registry Publisher ID：`t8star`
- 这是嵌在 ComfyUI 大目录里的独立 git 仓库；不要把外层 `F:\AI-T8-video-onekey\ComfyUI` 当成本项目仓库提交。
- 不要提交模型文件、缓存、`__pycache__`、`.tmp`、`.pytest_cache` 等产物。

## 关键文件

- `nodes_api.py`
  - Llama.cpp GGUF 本地模式和 API 模式都在这里。
  - `DEFAULT_LOCAL_MODEL_PATH` 和 `DEFAULT_LOCAL_MMPROJ_PATH` 指向默认 ToriiGate GGUF。
  - `_list_llm_gguf_paths()` 扫描 `ComfyUI/models/LLM`，把普通 GGUF 和 `mmproj` 分成两个下拉。
  - `_clean_float()` / `_clean_int()` 是后端 NaN/越界兜底，不要删。
  - `_build_local_chat_handler()` 优先使用 `Qwen3VLChatHandler`，并给 Qwen-VL 设置 `image_min_tokens=1024`。
- `nodes.py`
  - 原始 Grounding Builder 和 Transformers Captioner 在这里。
  - 文件底部把 `nodes_api.py` 的 API/GGUF 节点合并进 ComfyUI 的 node mapping。
- `js/toriigate_debug.js`
  - 目前不是调试空文件，而是 widget 状态 sanitizer 的 ComfyUI extension 入口。
  - 只负责挂载回调、恢复/保存/入队前清洗，以及绘制阶段仅修复 NaN 数字值。
  - 不要在 `onDrawForeground` 里反复清洗 combo/boolean；Nodes 2.0 会因此出现下拉/开关无法切换。
- `js/toriigate_widget_state.js`
  - 前端 widget 状态清洗和持久化的纯逻辑模块。
  - 负责兼容 Nodes 2.0 的对象型 combo 值、字符串布尔值、旧工作流错位值和 `properties.toriigate_widget_values` 持久化。
  - 相关行为由 `tests/test_widget_state.mjs` 覆盖。
- `js/toriigate_grounding.js`
  - 只控制 Grounding Builder 的动态显示/隐藏，不应影响 Vision Generate。
  - Nodes 2.0 下开关值可能是字符串，读取开关时必须经过布尔 coercion。
- `requirements.txt`
  - 只保留通用依赖，不钉版本。
  - 不强制写入 `llama-cpp-python`，因为它需要按 CUDA / 平台选择 wheel。
- `pyproject.toml`
  - Comfy Registry / 节点管理器发布元数据。
  - `[project].name` 当前为 `toriigate-t8`，`[tool.comfy].PublisherId` 当前为 `t8star`。
  - 修改版本号会触发 GitHub Action 发布。
  - 后续每次准备推送 GitHub 前，先更新 `[project].version`，确保 Registry 能发布新版本；普通修复默认递增 patch 版本，新增能力递增 minor，破坏性变更递增 major。
- `.github/workflows/publish_action.yml`
  - 官方 GitHub Actions 发布流程，使用仓库 secret `REGISTRY_ACCESS_TOKEN`。
- `.comfyignore`
  - Registry 打包排除列表，当前排除测试、`SKILL.md` 和 CI 配置等开发文件。
- `README.md`
  - 面向用户的中文说明。模型下载、wheel 下载、使用方式应优先更新这里。
- `README_EN.md`
  - 英文说明镜像。`README.md` 仍是默认中文首页，两个 README 顶部互相链接用于语言切换。

## 模型和依赖

默认模型路径：

```text
models/LLM/ToriiGate-0.5-Q8_0.gguf
models/LLM/ToriiGate-0.5-Q8_0.mmproj.gguf
```

模型下载地址：

```text
https://pan.quark.cn/s/cabaa25e75e5
```

llama-cpp-python wheel 下载地址：

```text
https://github.com/JamePeng/llama-cpp-python/releases
```

本机曾验证可用的 Python：

```text
F:\AI-T8-video-onekey\python\python.exe
```

本机曾验证 `llama_cpp 0.3.35` 可导入，且 `Qwen3VLChatHandler` 存在。

## 最近更新

- 2026-06-14：修复 `max_new_tokens` 每次运行/保存/切换 tab 后回落到 `64` 的问题。
  - 默认值统一为 `1024`，覆盖 `ToriiGate Llama.cpp Vision Generate`、原始 `ToriiGate Captioner`、前端 sanitizer 和后端兜底。
  - 前端会把用户手动设置的 `max_new_tokens` 存到节点 `properties.toriigate_widget_values`，后续 queue、serialize、restore 时优先恢复这个值。
  - 数字清洗现在把布尔值、空字符串、`null`、`undefined` 当作无效值，避免错位参数走 `0 -> 64` 的最小值路径。
  - 新增 `tests/test_defaults.py`，用于防止默认值和兜底行为回退。
- 2026-08-20：适配 ComfyUI Nodes 2.0 的 widget 交互。
  - 前端 sanitizer 拆成 `js/toriigate_debug.js` extension 入口和 `js/toriigate_widget_state.js` 纯逻辑模块。
  - 下拉菜单和开关只在用户回调后、恢复、保存、入队前清洗；绘制阶段只修复非有限数字，避免 Nodes 2.0 切换下拉/开关时被旧值覆盖。
  - combo、boolean、数值下拉和 `max_new_tokens` 都会把有效用户设置写入 `properties.toriigate_widget_values`。
  - `ToriiGate Grounding Builder` 的动态显示开关已兼容 `"false"` / `"0"` 这类字符串布尔值。
  - 新增 `tests/test_widget_state.mjs`，覆盖 Nodes 2.0 常见对象型 combo 值、字符串布尔值、非法值恢复、用户设置持久化和绘制阶段不覆盖 combo/boolean。
- 2026-08-20：按 ComfyUI 官方 Registry 流程准备节点管理器发布。
  - 新增 `pyproject.toml`，包名 `toriigate-t8`，Publisher ID `t8star`。
  - 新增 `.comfyignore`，避免测试和协作文档进入 Registry 发布包。
  - 新增 `.github/workflows/publish_action.yml`，推送 `pyproject.toml` 版本更新时自动调用 `Comfy-Org/publish-node-action@main`。
- 2026-08-24：评估并移植 PR #1 的 GGUF 占位文件修复。
  - 不直接 merge PR #1，因为它基于旧历史且测试导入路径不适配当前仓库。
  - `nodes_api.py` 会在模型下拉扫描时忽略 0 字节 `.gguf`，加载前也会拒绝空文件/非普通文件。
  - 新增 `tests/test_model_placeholders.py`，覆盖占位文件过滤、空文件拒绝和非空文件解析。
  - GitHub Issues 已开启，便于用户反馈问题。
- 2026-08-25：新增英文 README。
  - `README.md` 保持中文默认首页，顶部增加 English 链接。
  - 新增 `README_EN.md`，内容与中文 README 对齐，方便英文用户阅读。
  - 发布版本递增到 `1.0.2`。

## 已修复的重要问题

- `Vision Generate` 默认不再请求 `http://127.0.0.1:8080/v1/chat/completions`，而是优先走 `local_gguf`。
- `models/LLM` 下普通 GGUF 和 `mmproj` 已自动下拉扫描，不需要用户手填路径。
- 0 字节 `.gguf` 占位文件不会进入模型下拉；如果用户选择到空模型路径，后端会在加载前报出 manifest placeholder 相关错误。
- 文本 API 节点曾有 `actual_temperature` 未定义问题，已修。
- 切换 ComfyUI tab 后数字参数变 `NaN` 的问题已做双层兜底：
  - 前端：`js/toriigate_debug.js` 在节点创建、恢复、添加、绘制、queue 前清洗 widget。
  - 后端：`nodes_api.py` 在执行前用 `_clean_float()` / `_clean_int()` 清洗输入。
- 切换 tab 后出现 `decoding: <seed> not in ['sample', 'greedy_fast']` 的问题已修：
  - 根因是旧工作流/前端恢复按 widget 数组位置对齐，新增 `runtime/local_model_path/local_mmproj_path` 后可能产生参数位移。
  - `js/toriigate_debug.js` 现在会清洗 combo/string/bool/number，并识别旧版 Vision API widget 顺序做迁移。
  - `app.queuePrompt` 已加前置 sanitizer，避免节点在隐藏 tab 中未绘制时仍带错位参数入队。
- `max_new_tokens` 默认值已统一改为 `1024`：
  - `ToriiGate Llama.cpp Vision Generate` 的 UI 默认值、函数默认值和后端 NaN 兜底都是 `1024`。
  - `ToriiGate Captioner` 的同名参数默认值也同步为 `1024`。
  - `js/toriigate_debug.js` 会把用户设置的 `max_new_tokens` 写入节点 `properties.toriigate_widget_values`，避免运行、保存、切换 tab 后又回落到旧的最小值 `64`。
- `seed` 上限已从 `0xFFFFFFFFFFFFFFFF` 降到 `0xFFFFFFFF`，避免 JS 数字精度/恢复问题。
- `requirements.txt` 已放松为无版本约束的通用依赖列表。

## 已知问题和待完善

- `ToriiGate Captioner` 的 `caption()` 开头引用了未定义的 `toriigate_model`：
  - 位置在 `nodes.py` 的 `ToriiGateCaptioner.caption()` 开头。
  - 这看起来是遗留/迁移错误，原始 Transformers 节点可能无法正常运行。
  - 若用户反馈 Captioner 报错，应优先修这个，而不是改 GGUF 节点。
- `local_gguf` 依赖 `llama-cpp-python` 的实际 wheel 能力：
  - 必须有 Qwen 视觉 handler，尤其是 `Qwen3VLChatHandler`。
  - 如果用户环境只有旧版 llama-cpp-python，视觉节点会报 handler 不存在。
- `api_server` 模式只适配 OpenAI 兼容的 `/v1/chat/completions`。
  - 用户的 8080 如果不是 llama-server 或没有该 endpoint，会 HTTP 404。
  - 默认建议切回 `local_gguf`。
- 修改前端 JS 后必须重启 ComfyUI；浏览器如缓存旧 JS，需要硬刷新。
- GitHub 页面可能显示本仓库比上游 fork ahead/behind。
  - 不要随手点 `Sync fork`。
  - 这是 T8 定制版，除非明确要吸收上游，否则保持当前主线。
- `_list_llm_gguf_paths()` 当前扫描 `models/LLM`。Windows 大小写不敏感；如果未来要兼容 Linux，可考虑同时处理 `models/llm`。

## 验证命令

在仓库根目录运行：

```powershell
& "F:\AI-T8-video-onekey\python\python.exe" -m py_compile .\__init__.py .\init.py .\nodes.py .\nodes_api.py .\prompts.py
```

JS 语法检查：

```powershell
node --check .\js\toriigate_debug.js
node --check .\js\toriigate_widget_state.js
node --check .\js\toriigate_grounding.js
```

默认值回归测试：

```powershell
& "F:\AI-T8-video-onekey\python\python.exe" .\tests\test_defaults.py
& "F:\AI-T8-video-onekey\python\python.exe" .\tests\test_model_placeholders.py
```

前端 widget 状态回归测试：

```powershell
node .\tests\test_widget_state.mjs
```

检查本机 llama-cpp-python：

```powershell
& "F:\AI-T8-video-onekey\python\python.exe" -c "import llama_cpp, llama_cpp.llama_chat_format as f; print(llama_cpp.__version__); print(hasattr(f, 'Qwen3VLChatHandler'))"
```

检查本地模型下拉扫描：

```powershell
& "F:\AI-T8-video-onekey\python\python.exe" -c "import sys; sys.path.insert(0, r'F:\AI-T8-video-onekey\ComfyUI'); sys.path.insert(0, r'F:\AI-T8-video-onekey\ComfyUI\custom_nodes'); import comfyui_toriigate.nodes_api as n; print(n._list_llm_gguf_paths(mmproj=False)[:3]); print(n._list_llm_gguf_paths(mmproj=True)[:3])"
```

## Git 和发布

由于 Windows ownership / sandbox 限制，git 命令常需要带：

```powershell
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate ...
```

发布前检查：

```powershell
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate status -sb
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate ls-remote origin refs/heads/main
```

提交作者配置应使用 GitHub 账号身份：

```powershell
git config --global user.name "T8mars"
git config --global user.email "96167788+T8mars@users.noreply.github.com"
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate config --local user.name "T8mars"
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate config --local user.email "96167788+T8mars@users.noreply.github.com"
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate var GIT_AUTHOR_IDENT
```

- 推送前如果 `GIT_AUTHOR_IDENT` 不是 `T8mars <96167788+T8mars@users.noreply.github.com>`，先修正配置再提交。

Comfy Registry 本地验证：

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:GIT_CONFIG_COUNT = "1"
$env:GIT_CONFIG_KEY_0 = "safe.directory"
$env:GIT_CONFIG_VALUE_0 = "F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate"
comfy node validate
comfy node pack
```

`comfy node pack` 会生成本地 `node.zip`，验证后不要提交。

常规推送到 main：

```powershell
python -c "import tomllib, pathlib; data=tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8')); print(data['project']['version'])"
# 先按语义化版本规则更新 pyproject.toml 的 [project].version，再提交。
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate add <files>
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate commit -m "<message>"
git -c safe.directory=F:/AI-T8-video-onekey/ComfyUI/custom_nodes/comfyui_toriigate push origin main
```

- 除非用户明确要求只同步源码不发布 Registry，否则后续每次推送 GitHub 前都要把 `pyproject.toml` 的 `[project].version` 一并递增并纳入同一个提交。
- 版本递增是 Registry 发布触发条件；只推代码不改 `pyproject.toml` 时，`.github/workflows/publish_action.yml` 不会自动发布新节点包。
- 如果不是用户明确要求覆盖，不要 force push。

## 协作注意事项

- 开始任务前先读 `SKILL.md`、`README.md`、`nodes_api.py`、相关 JS。
- 不要把 README 当作唯一事实来源；代码优先。
- 用户偏好直接可用的本地 ComfyUI 节点，优先修工作流实际报错。
- 对本地 Windows 整合包任务，优先使用 `F:\AI-T8-video-onekey\python\python.exe` 验证。
- 代码改动后至少跑 `py_compile`；涉及 JS 时再跑 `node --check`。
- 涉及前端 UI 的问题，提醒用户重启 ComfyUI 和硬刷新浏览器。
- 依赖不要随便钉版本；`llama-cpp-python` 不要写死在 `requirements.txt`，除非用户明确要求。
- 继续维护 README 时保持中文主文档，并保留上游项目/模型来源链接。
