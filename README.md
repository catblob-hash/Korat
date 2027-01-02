<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Korat-Profile/marks/korat-wordmark-on-dark.svg">
    <img src="Korat-Profile/marks/korat-wordmark-on-light.svg" alt="Korat" width="300">
  </picture>
</h1>

**Local image, video, speech, music and language models on your own GPU.** Build a workflow in the desktop app or serve models through an OpenAI-compatible API.

[Download Korat 1.0.0](https://github.com/korat-org/Korat/releases/tag/v1.0.0) · [Plugin catalog](plugins/catalog.json) · [Register a plugin](docs/registration.md)

## Get started

Choose **No engine** to open a local workflow immediately. Basic nodes, compatible WebAssembly plugins, the gateway and MCP tools run inside Korat. API nodes connect to the provider you select. For iPhone and iPad, [build the iOS app with Xcode](docs/ios.md).

### Run models on a GPU

1. Install the desktop app on Apple Silicon or Windows x86-64. The macOS app connects to a GPU machine over SSH. Windows also supports a local instance.
2. Create an instance, select the GPU machine and choose a service version. The app checks the downloaded archives and installs the matching kernel library.
3. Put checkpoints under `~/.korat/models` on the GPU machine. Open **Instances → Plugin Store** to install plugins, choose a source or check for updates.

| Kernel library | GPU targets | GPU machine |
| --- | --- | --- |
| [korat-rdna4](https://github.com/korat-org/korat-rdna4/releases/tag/v1.0.0) | AMD RDNA 4, gfx1200 and gfx1201 | Linux and Windows x86-64 |
| [korat-blackwell](https://github.com/korat-org/korat-blackwell/releases/tag/v1.0.0) | NVIDIA Blackwell, sm_120 | Linux x86-64 preview, hardware validation pending |

## Plugins

Open **Plugin Store** in the instance menu or from the node sidebar. Search by plugin, author, tag or node ID. For example, try `load-vae`, `#speech` or `@korat`. Select **Missing plugins** to find dependencies for the active workflow. Select a plugin to inspect its nodes, switch compatible versions or copy its checksum.

GitHub, GitLab and Codeberg repositories can each publish independently. Install the [release check](docs/registration.md#repository-checks) in each repository. Manage listings and linked accounts in **Plugin manager → My plugins**.

To [register a plugin](docs/registration.md), use **My plugins** to verify ownership and submit its public repository URL. The catalog reads the English description, README, topics, preview and available download counts from the repositories. Registration is automatic. A matching hash verifies file integrity. Review the source before installing a community plugin.

The service includes ten official WebAssembly plugins for offline setup. They use the same package format and update API as community plugins. Each release pins the names, sizes and SHA-256 hashes of its files across mirrors.

- [Picture and Video Model Executor](https://github.com/korat-org/korat-plugin-picture-and-video) · image · video · diffusion
- [Language Model Executor](https://github.com/korat-org/korat-plugin-language-models) · language · LLM · VLM
- [ACE-Music Model Executor](https://github.com/korat-org/korat-plugin-ace-music) · music · audio · song
- [Chatterbox Model Executor](https://github.com/korat-org/korat-plugin-chatterbox) · speech · audio · TTS
- [Drama 3 Model Executor](https://github.com/korat-org/korat-plugin-drama-3) · speech · audio · TTS
- [Kokoro Model Executor](https://github.com/korat-org/korat-plugin-kokoro) · speech · audio · TTS
- [OmniVoice Model Executor](https://github.com/korat-org/korat-plugin-omnivoice) · speech · audio · TTS
- [Qwen3-TTS Model Executor](https://github.com/korat-org/korat-plugin-qwen3-tts) · speech · audio · TTS
- [VoxCPM Model Executor](https://github.com/korat-org/korat-plugin-voxcpm) · speech · audio · TTS
- [YuE2 Model Executor](https://github.com/korat-org/korat-plugin-yue2) · music · audio · song

[Write a plugin](docs/plugins.md) · [Registration and mirrors](docs/registration.md) · [Studio API](docs/backend-api.md) · [Serving models](docs/serving.md) · [Build from source](docs/building.md)

## 中文

选择「无引擎」即可直接打开本地工作流，无需下载服务端。基础节点、兼容的 WebAssembly 插件、网关和 MCP 工具由前端运行。iPhone 和 iPad 可按 [iOS 构建说明](docs/ios.md) 使用 Xcode 安装。

在自己的显卡上运行图片、视频、语音、音乐和语言模型。安装桌面版后，新建实例并选择 GPU 主机。服务首次运行会离线导入官方插件，在**实例 → 插件商店**或工作流的节点栏里打开商店，选择下载源、检查更新、停用或卸载。可用 `#标签`、`@作者`、节点名或节点 ID 搜索。在「缺失插件」里补齐当前工作流的依赖，在「版本」里选择与当前实例兼容的发行版。

GitHub、GitLab 和 Codeberg 仓库都可独立发版。先为每个仓库配置[发布校验](docs/registration.md#repository-checks)，在「我的插件」管理账号和上下架。作者用仓库所有者账号在「我的插件」中提交公开仓库地址，详见[登记说明](docs/registration.md)。系统从仓库读取英文简介、README、标签、预览图和可用的下载统计。每个版本单独校验镜像，同版文件内容不一致会拒绝登记。登记没有人工审核，哈希一致不能证明插件安全。

## Community

Questions, feedback and chat are on the [Korat Discord](https://discord.gg/2geCAahrgM): `#frontend` for the app, `#backend` for the server and the engine, and general chat in English (`#chat`) and Chinese (`#chat-zh`).

News, demos and release notes: [X](https://x.com/catblob_hash), [YouTube](https://www.youtube.com/@catblob-hash), and [Bilibili](https://space.bilibili.com/3706974459922570) in Chinese.

[Support Korat on Ko-fi](https://ko-fi.com/X5L4284056)

## License

[Licensing by component](LICENSING.md) · [Third-party notices](THIRD-PARTY-NOTICES.md)
