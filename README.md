# MiniMaxH3 长视频操作台（lanxi）

独立 ComfyUI 插件，只注册两个节点：

- **MiniMaxH3长视频操作台（lanxi)** — 1‑8 段分段编排、每段首/尾帧、参考图/视频/音频、RefMod、LoRA
- **MiniMax-H3 长视频分段采样（lanxi）** — 分段采样、潜空间续接、音视频解码与拼接

节点 ID、socket 类型和 API 路由都使用 lanxi 命名空间，避免与 GH/RefMod 旧插件冲突。

## 安装

1. 将仓库放到 ComfyUI/custom_nodes/ComfyUI-MiniMaxH3-lanxi；
2. 重启 ComfyUI；
3. 搜索 lanxi，添加上述两个节点。

## 依赖（单独安装本插件即可使用）

- 主功能（分段编排、潜空间续接、RefMod、缓存）**全部自包含**，无需额外插件。GH 与 RefMod 的代码已随本插件一起提供。
- 需要模型文件：MiniMax H3 主模型（ComfyUI 常规 H3 模型目录）；如使用 SelfLift 二采，需将放大模型放入 `models/latent_upscale_models`。
- **SelfLift 二采（可选）**：仅当开启 `selflift` 时需要额外安装 [comfyui-SelfLift](https://github.com/facok/comfyui-SelfLift.git) 插件与一个 latent upscaler 模型。未安装时插件会自动降级为标准采样并在报告中给出提示，**不会影响其余功能**。
- Python 依赖见 `requirements.txt`（多为 ComfyUI 自带）。

## 说明

- 分段参考中的图片/视频/音频可拖动排序；
- 视频参考的喇叭开启时其原声作为音频参考，关闭则无音频参考；
- 单独上传的音频在没有视频原声时作为 <Audio 1>；
- 分段提示词框支持鼠标滚轮滚动；
- 段 LoRA 与全局参考 LoRA 改为可搜索下拉框：点击展开后搜索框就在列表最上方，输入关键字即时过滤，回车可选中唯一匹配项，Esc 或点击别处关闭；列表多列平铺，一页显示所有 LoRA，不用拖滚动条。

## 可选联动：整块分段提示词（SwapMotion Studio）

如果同时安装了 `ComfyUI-MiniMaxH3-SwapMotion-Studio`，可以用它的「MiniMax H3 分段提示词输入（岚汐）」节点一次粘贴整块提示词，按 `【段N】` 自动分到各段。把该节点的 `segments` 输出接到**长视频操作台**的 `prompt_override` 输入，操作台输出的 `segments` 就已经带着各段提示词，再照常送给采样器即可。

接上之后，面板的段提示词框会**自动置灰只读**，并显示节点按段号切好的文字；节点没写到的段会注明「仍用面板文字」。断开连线后自动恢复可编辑，一眼就能看出提示词到底走没走节点。

段号是 1 起，只有写到的段会被覆盖，其余段保留面板原文；超出段数的段号会被忽略并在控制台写入日志。不接这个输入时行为与之前完全一致。本插件内置协议解码，不硬依赖 SwapMotion 插件即可加载工作流。

## 任意长度续写（一次跑一段，内存不随段数增长）

一次运行跑很多段时，所有段的帧会先堆在内存里再拼接，段数多会吃内存。若要生成很长的视频，可以**每次只跑一段、用缓存把续写状态串起来**：

1. 在长视频操作台把「运行范围」设成只跑第 1 段，接上「潜空间缓存（lanxi）」节点；
2. 跑完后把范围改成第 2 段再跑——缓存会自动恢复上一段的潜空间尾帧，接缝照常连续；
3. 依次跑第 3、4、… 段，每段都是独立的 ComfyUI 运行，内存只占一段，段数不受限；
4. 最后用 VideoHelperSuite 等工具把各段视频文件拼成一条。

缓存默认保存到 `ComfyUI/temp/lanxi_h3_latent_cache/`，每次生成新快照不覆盖历史；某段不满意时把 `cache_version` 设为 `-1` 即可从上一段重跑。首次跑之前请先清空缓存目录，避免误加载旧快照。

## 闭环漂移校正（解决越跑越脏 / 越跑越暗）

潜空间续接是自回归的：每段都从噪声起步，只有上一段的 7 个 token 被钉住。每过一次采样器，画面分布都会向模型均值滑一点，亮度、饱和度、对比度逐段累积漂移——这就是"段数越多画面越脏"。像素级颜色匹配救不了，因为漂移的潜空间仍会被原样传给下一段。

采样节点上的 **`闭环漂移校正`（drift_anchor，默认 0.35）** 在潜空间内部形成反馈：

1. 第 1 段采样后记录视频潜空间的逐通道均值/方差作为**锚点**；
2. 之后每段只把**新生成的部分**向锚点做仿射校正；携带的 7 个 token 逐位不动，接缝完全不受影响，前几帧做渐变过渡避免统计突变；
3. 校正后的尾帧和锚点一起写入缓存——所以"一次跑一段"也能持续闭环。

参数：

- `闭环漂移校正`：`0` 关闭；`0.25~0.5` 推荐；`1.0` 完全匹配第 1 段分布（若场景本身有明显明暗变化会过度压制）。
- `锚点锁定第一段`（drift_lock，默认开）：开=始终锁定第 1 段，防止单调漂移；关=用指数平滑缓慢跟随，适合光照本来就会变化的内容。

报告里会显示 `Drift anchor: ON` 以及锚点建立/恢复的位置。

## 后接 H3 Upscale Video

长视频采样节点只输出 `frames / audio / last_frame / report / segment_info`，不再提供 `latent` 输出。WAS 的 **H3 Upscale Video** 接收 `VIDEO / IMAGE`，会自己用外接 VAE 编码源画面并分块重采样。

推荐连法：

1. 采样节点关掉 `selflift`；
2. `frames` + `audio` → `Create Video`（`fps=24`）→ `H3 Upscale Video.source`；
3. 同一个 H3 模型接 `model`，另接正向/负向 conditioning；
4. 单独放 `Load VAE`：视频 VAE 接 `vae`，音频 VAE 可接 `audio_vae`；
5. `H3 Upscale Video.video` → `Save Video / Preview Video`。

注意：如果只把 `frames` 接到 `source`，H3 Upscale Video 会按 24 fps 处理，但不会自动带上原声音；要保留声音必须先用 `Create Video` 把 `frames` 和 `audio` 打包。

