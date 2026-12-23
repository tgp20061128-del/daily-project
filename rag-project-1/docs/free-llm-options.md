# 免费大模型（RAG 可用）

整理于 2026-12-01，来源为各家官方文档与 11 月底的第三方核对。免费额度经常变，用之前先看一眼官方 limits 页。

## 已有的

- **Groq** — `https://api.groq.com/openai/v1`，`openai/gpt-oss-120b`，30 RPM / 1,000 RPD / 8,000 TPM / 200,000 TPD。已接好（`app/groq_client.py`）。实测问题：从这台 VM 调经常随机断连（54/80 条失败），不是模型问题。
- **Zhipu / Z.AI** — `https://open.bigmodel.cn/api/paas/v4`，`glm-4.7-flash`，免费 Flash 模型。已接好（`app/zhipu_client.py`）。同样被随机断连堵住（5 次尝试只评出 3 条）。
- **OpenRouter** — `https://openrouter.ai/api/v1`，`:free` 模型 20 RPM，50 RPD（没买过 credits）；累计买过 $10 credits 后 1,000 RPD。免费名单每周轮换，现包括 Gemma 4、Nemotron、gpt-oss-20b、GLM 5.2 等。50/天跑不完一次全量评测（一次全量要 160+ 次调用），只够冒烟测试。Relay 里已有 OPENROUTER_API_KEY。

## 值得新接的（按 RAG 评测需求排）

### 1. Google AI Studio（Gemini API）— 首选
- 入口：`https://generativelanguage.googleapis.com/v1beta/openai/`（OpenAI 兼容）
- 模型：`gemini-2.5-flash`，1M 上下文；另有 Flash-Lite、Gemma 开源模型
- 额度：2.5 Flash 约 15 RPM / 1,500 RPD / 1M TPM（2026 年中数据）；注意 11 月后新出的 3.x Flash 额度收紧很多（3.8/3.6 Flash 每天只有 20 次，3.5 Flash-Lite 500 次），先用 2.5 Flash
- 优点：每天 1,500 次足够跑全量评测；1M 上下文塞长检索结果不愁；不用绑卡
- 注意：免费档的 prompt 可能被 Google 拿去训练模型；额度按模型分开算

### 2. Cerebras — 次选，和 Groq 跑的是同一个模型
- 入口：`https://api.cerebras.ai/v1`（OpenAI 兼容）
- 模型：`gpt-oss-120b`（和 Groq 全量跑的是同一个模型，分数可直接对比）、Qwen3-235B、Llama 3.3 70B（2026-02 已下线，调用前先查 live 列表）、GLM 4.7
- 额度：30 RPM / 60K TPM / 每天 100 万 tokens，不用绑卡
- 优点：速度极快（2,000+ tokens/秒）；同一个 120B 模型，评测分数可比
- 注意：免费档上下文暂时只给 8,192 tokens——RAG prompt 带 10 段检索结果可能超，得先量一下 prompt 长度；额度按 tokens 算不是按次数算

### 3. SiliconFlow（硅基流动）— 已备选，未接
- 入口：`https://api.siliconflow.cn/v1`（OpenAI 兼容）
- 永久免费模型：Qwen3-8B、GLM-4-9B-0414、GLM-Z1-9B-0414、DeepSeek-R1-0528-Qwen3-8B（Free）、Qwen3.5-4B 等；约 30 RPM / 60K TPM
- 新账号另送 $200 试用额度（90 天有效），可用来调 DeepSeek-R1/V3 等大模型
- 注意：免费模型都是 8B 左右的小模型，做生成可以，做 RAGAS 评委不太够；大模型要走试用额度

## 只够冒烟测试的
- **SambaNova Cloud** — `https://api.sambanova.ai/v1`，gpt-oss-120b、gemma-4-31B-it，免费档每模型 20 RPM / 20 RPD / 20 万 tokens/天。20 次/天只够测通不通。
- **Cloudflare Workers AI** — 已有 Cloudflare 账号，不用新注册；每天 10,000 Neurons，模型偏小（Llama 3.1 8B 等），上下文 2K–8K，OpenAI 兼容不完全。
- **NVIDIA NIM** — 免费做原型，约 1,000 次/天，Nemotron、DeepSeek V4.1 Flash、Gemma 等，OpenAI 兼容不完全。

## 已死 / 不稳的
- **GitHub Models** — 2026-07-30 已下线。
- **Mistral La Plateforme** — 11 月有来源说已不再免费，另有来源说 Experiment 档每月约 10 亿 tokens 但要绑手机号，不确定。
- **Hugging Face Inference** — 免费用户额度 11 月后有来源说已停，不确定。
- **Together AI / Fireworks** — 只有一次性试用额度，不是永久免费。

## 下一步建议
先接 Gemini（2.5 Flash）做全量评测的主力，Cerebras（gpt-oss-120b）做对照——同一个模型可以验证 Groq 那次 26 条的分数是不是稳定。接法和 Groq 一样：新 client 文件 + `--client` 参数，10 条冒烟先跑通再跑全量。
