# RAG 项目 1：企业级 RAG 知识库（带评测）

状态：骨架 + BM25 + Chroma 向量检索 + RRF 混合检索 + bge-reranker 重排已建成（2026-11-26）；2026-12-23 语料扩到 30 篇 / 99 个 chunk 并新增安全扫描、Agentic RAG、GraphRAG，2026-12-25 默认检索切到带拒答门的保位融合（见“2026-12-23 扩展”一节，30 篇口径与旧 7 篇口径分开标注）。旧状态：语料 7 篇自写文档 / 76 个 chunk，评测集 100 条（5 类 × 20 条）。RAGAS 检索侧评测已接入（2026-11-27，不用 LLM）；faithfulness / answer relevancy 的代码已接好（2026-11-28，评判器可插拔，假评判冒烟已跑通），真分数已拿到第一批（2026-11-30–12-01，智谱 + Groq，见“RAGAS 答案侧评测”），但都没跑全，堵点是接口每次调用随机断连。

## 栈
- API：FastAPI + Uvicorn
- 切分：按标题 / 段落切分，500 字符 / 50 字符重叠（`app/chunk.py`）
- 检索：BM25（jieba 分词 + 去停用词 + 拒答门）+ Chroma 向量检索，RRF（k=60）融合；三种模式同一拒答门，见“实测结果”
- 向量模型：默认 Chroma 自带 all-MiniLM-L6-v2（ONNX，英文）；中文改用 BAAI/bge-small-zh-v1.5（sentence-transformers + CPU 版 torch，`--embedding bge-small-zh-v1.5`），见“实测结果”
- 重排：BAAI/bge-reranker-base（CrossEncoder，278M 参数，~1.1GB），混合检索先取 Top-10 再重排到 Top-3；`/ask` 用 `mode=hybrid_rerank`，评测用 `evaluate.py --rerank`
- 评测：自建评测集 + 自研命中率脚本（`app/evaluate.py`）；RAGAS 检索侧指标已接入（`app/ragas.py` + `app/ragas_eval.py`，不用 LLM），答案侧 faithfulness / answer relevancy 也已接入（`app/ragas_judge.py` 可插拔评判器，见“RAGAS 答案侧评测”），真分数待 key
- 生成：`app/generate.py`（OpenAI 兼容 `/chat/completions`，标准库 urllib，无新增依赖）+ `/ask` 的 `generate=true` 参数（默认 false，只检索）；只根据检索到的片段回答，带 `[doc_id:chunk_id]` 引用，资料外不编造；拒答题不进 LLM。配置只读 `.env`（`LLM_API_KEY / LLM_BASE_URL / LLM_MODEL`），未配置时 `generate=true` 返回引用 + “LLM 未配置”提示。实测：88 个单测全过（含 31 个答案侧评测新单测，假评判/假客户端，不调真实接口）；真接口未实测——需要 key 才能跑，见“下一步”第 4 条。
- 部署：`docker-compose.yml`（本机无 Docker，未验证 compose 启动；本地先用 `uvicorn` 跑）

## 目录
```
app/
  main.py        # FastAPI：/health /ask /ingest；/ask 支持 mode=pinned/bm25/vector/hybrid/hybrid_rerank（默认 pinned：拒答门 + 保位融合），generate=true 时用 LLM 生成带引用答案
  generate.py    # LLM 生成答案：OpenAI 兼容接口，只读 .env 配置，只根据检索片段回答（2026-11-28 新增）
  chunk.py       # Markdown 切分
  retrieval.py   # BM25 + Chroma 向量库 + RRF 混合 + 拒答门 + bge-reranker（Reranker 类，懒加载）
  ingest.py      # 读 data/docs/*.md，建索引到 data/index.json
  evaluate.py    # 跑评测集，四组对比（--qa 选文件，--embedding 换模型，--out 选输出，--rerank 加重排组）
data/docs/       # 样例语料：30 篇文档 / 99 个 chunk（01–07 为最初 7 篇 RAG 主题文档，08–30 为 2026-12-23 扩的 Transformer/BERT/GPT/RAG 论文与工具链主题）
data/chroma/     # Chroma 持久化库（自动生成，可删后重建；已在 .gitignore）
eval/
  qa_seed_20.jsonl  # 20 条种子题：5 类 × 4 条（事实 / 跨文档综合 / 多轮追问 / 拒答 / 格式与引用）
  qa_100.jsonl      # 100 条评测集：5 类 × 20 条，含原 20 条原样不动 + 新增 80 条
  results.json      # 20 条集在新语料上的默认 embedding 三组对比实测
  results_bge.json  # 20 条集在新语料上的 bge 三组对比实测
  results_100.json  # 100 条集 bge 三组对比实测（主结果）
  results_100_default.json  # 100 条集默认 embedding 三组对比实测
  results_100_rerank.json   # 100 条集 bge 四组对比实测（含混合+重排）
  results_100_rewrite.json  # 100 条集 bge 改写前后三组对比实测（--rewrite）
tests/
  test_retrieval.py # BM25 + 切分 + 拒答门单测（17 个，含新门规则单测）
  test_hybrid.py    # RRF 融合 + 向量召回 + 混合拒答单测
  test_rerank.py    # 重排排序 + 混合+重排 + 门在重排前生效（5 个，用替身模型，不加载真实模型）
  test_rewrite.py   # 上下文改写：补词、去重、代词不补、无 history 原样、改写翻转排序、/ask history 字段（9 个）
  test_generate.py  # LLM 生成：提示词只用资料 + 带引用、未配置不调用、拒答题不进 LLM、/ask generate 开关（10 个，假客户端）
```

## 实测结果（2026-11-26，样例语料 7 篇文档 / 76 个 chunk，Top-3 命中）

三组同一规则、同一拒答门，对比的是排序本身。100 条集是主评测（20 条集是 4-chunk 时代的种子集，在新语料上只作回归对照）。

### 100 条集，中文 embedding：BAAI/bge-small-zh-v1.5（512 维）——主结果

| 模式 | 总分 | Top-1 | fact | cross_doc | multi_turn | no_answer | format |
|---|---|---|---|---|---|---|---|
| 纯 BM25 | **98/100** | 87/100 | 20/20 | 20/20 | 18/20 | 20/20 | 20/20 |
| 纯向量（bge） | 86/100 | 80/100 | 18/20 | 16/20 | 14/20 | 20/20 | 18/20 |
| 混合 RRF | 95/100 | 87/100 | 20/20 | 17/20 | 18/20 | 20/20 | 20/20 |

结论：**混合还是没有超过纯 BM25**（95 对 98），但差距从 4-chunk 时的 19/20 对 20/20 缩小到只差 3 条，且 Top-1 打平 87/100。混合错的 5 条里 3 条是 cross-01/02/03——期望文档是只有 2 个 chunk 的薄文档 02，新文档把同一概念讲得更深，02 被挤出 Top-3；1 条是 multi-02（同下）；1 条是 multi-11，融合后的 Top-1 被拒答门拦下（RRF+门交互问题）。向量单用 86/100，说明 bge 本身合格，但 Top-1 80/100 仍明显弱于 BM25 的 87/100。

### 100 条集，混合 + bge-reranker 重排（BAAI/bge-reranker-base，278M 参数，~1.1GB）

混合先取 Top-10 候选，交叉编码器逐对打分后重排到 Top-3；拒答门仍作用在融合 Top-1、重排之前（重排只能调顺序，不能复活拒答）。见 `eval/results_100_rerank.json`。

| 模式 | 总分 | Top-1 | fact | cross_doc | multi_turn | no_answer | format |
|---|---|---|---|---|---|---|---|
| 纯 BM25 | **98/100** | 87/100 | 20/20 | 20/20 | 18/20 | 20/20 | 20/20 |
| 混合 RRF | 95/100 | 87/100 | 20/20 | 17/20 | 18/20 | 20/20 | 20/20 |
| 混合 + 重排 | 94/100 | **89/100** | 20/20 | 17/20 | 17/20 | 20/20 | 20/20 |

结论：**重排也没有超过 BM25，Top-3 还比混合少 1 条（94 对 95），但 Top-1 从 87 提到 89，是四组里最高的。** 重排把 4 条的 Top-1 纠正了（fact-04、fact-07、format-04、multi-13），也把 2 条的 Top-1 带偏了（format-02、multi-16）；Top-3 上 cross-03 被重排捞回、cross-07 和 multi-16 被挤出，净 -1。拒答类没被重排带坏：no_answer 仍是 20/20。重排的价值在“第一条最准”而不是“前三条全中”——对只要首条答案的场景有用，对要求 Top-3 召全的场景没收益。成本不低：本机 CPU 上 100 题 × 10 候选逐对打分约 21 分钟，模型常驻内存约 1.3GB；生产上应只对 Top-10 重排、不要全库打分。

### 100 条集，多轮追问上下文改写（规则式，不用 LLM）

多轮追问是省略句（“那它和单纯向量检索比有什么优势？”“刚才说的重叠，具体是多少字符？”），缺了前文的主语和主题词。改写方法（`app/retrieval.py` 的 `rewrite_query`，评测用 `evaluate.py --rewrite`）：取上一轮问题（`follow_up_to` 链，18 条多轮题有上文），把其中当前问题没有的内容词（jieba 分词 + 去停用词，长度 ≥ 2，纯数字除外）去重后追加到问题末尾，原问题措辞不动；代词它/这/那是停用词，永不补入；没有上文的问题原样检索。`/ask` 加可选 `history` 字段（list[str]，最老在前），不传时行为与原来完全一致。见 `eval/results_100_rewrite.json`。

| 模式 | 改写前总分 | 改写后总分 | 改写前 multi | 改写后 multi | 改写前 Top-1 | 改写后 Top-1 |
|---|---|---|---|---|---|---|
| 纯 BM25 | 98/100 | **100/100** | 18/20 | **20/20** | 87/100 | 88/100 |
| 纯向量（bge） | 86/100 | 91/100 | 14/20 | 19/20 | 80/100 | 84/100 |
| 混合 RRF | 95/100 | 97/100 | 18/20 | **20/20** | 87/100 | **90/100** |
| 混合 + 重排 | 94/100 | 97/100 | 17/20 | **20/20** | 89/100 | **92/100** |

结论：**改写把多轮类修满了。** BM25 从 98 冲到 **100/100**——这是本项目第一次满分；multi-01（补“混合 单一”）和 multi-02（补“rag 文档 切分 一般 多大”）都被修回来。混合 Top-1 提到 90/100，超过了重排组的 89/100，而且不用 1.1GB 模型、不用 21 分钟。重排组补跑后（`eval/results_100_rewrite_rerank.json`，CPU 上约 22 分钟）：改写 + 重排 97/100，Top-1 **92/100，是全部模式里的最高**，多轮也满了 20/20——重排在改写后不再丢 Top-3（94→97 追平混合），只继续做它最擅长的事：把第一条排准（相对混合纠正 fact-04、multi-01、format-04，带偏 multi-02、format-02、fact-07，净 +2）。其他四类零回归（只有 multi_turn 一栏变了），拒答仍是 20/20——拒答题没有 `follow_up_to`，改写路径根本不会触发。向量组 multi 从 14 提到 19，只剩 1 条未修（multi-11，RRF+门交互的老问题，改写补词后仍被门拦下）。局限：规则式改写只会补词，不能做真正的指代消解（“那它呢”且上文无主题词时无能为力）；复杂省略仍需 LLM 改写。

### 逐文档多样化：Top-k 每文档限 1 个 chunk（2026-11-28）

**问题。** cross_doc 是最弱的一类。期望文档 02 只有 2 个 chunk，深文档（05、07 各 14 个 chunk）把同一概念讲得更深，Top-3 常被同一文档的 3 个 chunk 占满，02 被挤出。逐条诊断（100 条集）：

- cross-01：02 的最佳 chunk 在融合排名第 12，根本进不了 Top-3
- cross-02：02 的最佳 chunk 融合排名第 4，Top-3 被 04 的两个 chunk 和 01 占了
- cross-03：Top-3 全是 07 的 chunk
- 同理 fact-02、format-04：Top-3 全是同一文档的 chunk，期望文档 01 在第 4 位
- multi-02（BM25）：01 的 chunk 排第 6，被 05 的两个 chunk 和 07 挡住

**方法。** `app/retrieval.py` 的 `diversify_ranking`：对最终 Top-k 做贪心逐文档限额——按分数顺序取，每文档最多 `MAX_CHUNKS_PER_DOC` 个 chunk（默认 1，即每文档 1 个 chunk），跳过的 chunk 记下来，最后凑不够 Top-k 时再按原顺序补回（结果永远不短于原来）。Top-1 永远不动（第一个 chunk 直接取）；拒答门读的是限额前的 Top-1，行为不变；三个检索入口（BM25、向量、混合）和重排后的 Top-10 都走同一函数。开关：`evaluate.py --max-per-doc`（默认 1）和 `--no-diversify`。

为什么是 1 而不是 2：两个限额都实测过（100 条集 + 20 条集，改写开/关）。cap-1 在所有模式上都优于 cap-2（混合 97/99 对 96/98，cross_doc 19/20 对 18/20），且零回归；代价是 Context Recall 下降更多（见下）。评测集的 ground truth 是文档级，Top-k 里文档越多样，命中期望文档的概率越高——cap-1 是这个度量下的最优组成。

**结果（100 条集，bge，见 `eval/results_100_diversified.json` / `eval/results_100_rewrite_diversified.json`）。**

| 模式 | 改写前（限额前 → 后） | 改写后（限额前 → 后） | cross_doc（改写前） | cross_doc（改写后） |
|---|---|---|---|---|
| 纯 BM25 | 98 → **99** | 100 → 100 | 20/20 | 20/20 |
| 纯向量（bge） | 86 → **89** | 91 → **94** | 16 → **17** | 16 → **17** |
| 混合 RRF | 95 → **97** | 97 → **99** | 17 → **19** | 17 → **19** |
| 混合 + 重排 | 94 → **95** | 97 → 97 | 17 → 17 | 17 → 17 |

修掉的题（逐条核对过，无一处变坏）：混合 cross-02、cross-03；向量 cross-01、fact-02、format-04；BM25 multi-02；重排 multi-16（无改写时）。Top-1 在所有模式、所有变体里一个都没变（限额不动第一名）。

**RAGAS（见 `eval/results_ragas_diversified.json`，官方驱动 `app/ragas_eval.py` 重跑验证过，与上表同一批 Top-3）。**

| 模式 | CP（前 → 后） | CR（前 → 后） | MRR（前 → 后） | Hit@3（前 → 后） |
|---|---|---|---|---|
| 混合 | 0.876 → 0.898 | 0.216 → 0.142 | 0.881 → 0.898 | 0.938 → 0.963 |
| 混合 + 改写 | 0.907 → 0.929 | 0.230 → 0.149 | 0.912 → 0.929 | 0.963 → 0.988 |
| 纯 BM25 | 0.879 → 0.904 | 0.223 → 0.149 | 0.898 → 0.904 | 0.975 → 0.988 |
| 纯向量 | 0.770 → 0.787 | 0.184 → 0.130 | 0.781 → 0.802 | 0.825 → 0.863 |

**诚实说明——Context Recall 下降了。** CR 从 0.216 降到 0.142（混合），因为限额后每个文档最多取回 1 个 chunk，同一期望文档的第 2、3 个 chunk 被换成了别的文档的 chunk。这是限额的机械代价，不是答案丢了：答案通常只在 1 个 chunk 里，而 Hit@3、MRR、CP 全部上升，说明答案 chunk 仍在窗口内且排得更准。CR 回答的是“整篇文档找回来多少”，不是“答案找没找到”——对问答来说，后者才是要优化的。如果未来有场景更看重“同一文档找全”，把 `--max-per-doc` 设回 2 即可（混合 96/98，CR 0.184，仍优于限额前）。

**重排组没修掉 cross_doc——原因已查清。** 重排的 cross-01/02/07 失败不是 Top-3 被单文档占满，而是：cross-01 的 02 根本不在重排候选里（融合排名第 12，候选只取 Top-10）；cross-02 的 02 经交叉编码器打分后排第 6（0.78 分，低于前三名的 0.97/0.93/0.89）；cross-07 的 05 的 5 个 chunk 全被排在第 4~8 名。限额只动最终 Top-3 的组成，动不了候选覆盖和交叉编码器自己的打分，所以重排组的 cross_doc 停在 17/20。这是下一步的靶子：加深重排候选（candidate_k 15~20，让 cross-01 的 02 进池）或文档级融合。

**Top-5 重排候选不行。** 顺手用同一批交叉编码器打分模拟了 candidate_k=5（逐对打分与 k 无关，模拟精确）：100 条集上混合 + 重排从 94 掉到 93（无改写）、97 掉到 96（有改写），cross_doc 17→16——省一半打分时间，代价是丢一条跨文档题。候选保持 10，不动。

**20 条集回归（见 `eval/results_diversified.json`）。** BM25 18→**19**（multi-02 修回），向量 13→**16**，混合 16→**18**；Top-1 不变。20 条集上的 multi-01 仍未修回（01 的 chunk 在 BM25 里排第 5，限额只保证 Top-3 里文档多样，排第 5 的进不来）——和 cross-01 一样，是“候选深度/融合排名”问题，不是“Top-3 组成”问题。

### RAGAS 检索侧评测（不用 LLM，见 `eval/results_ragas.json`）

RAGAS 里不需要 LLM 的两个检索指标，用评测集的 ground truth 直接算，不调任何 API、不需要 key。跑法：`.venv/bin/python -m app.ragas_eval`（实现在 `app/ragas.py` + `app/ragas_eval.py`，公式单测见 `tests/test_ragas.py`）。

相关性判定：评测集每条题只标了一个期望文档（`expected_doc`），没有 chunk 级标注，所以**相关 chunk = 期望文档的全部 chunk**。这是一个诚实的近似，由此带来两个必读的说明：

- Context Recall 的分母是期望文档的总 chunk 数（2~16 个），Top-3 最多取回 3 个，所以它的上限不是 1.0——全量 80 条的上限均值只有 0.366（2-chunk 文档上限 1.0，16-chunk 文档上限 3/16 = 0.1875）。表中 CR 要对照“CR 上限”读：BM25+改写 0.240 是上限的 65.5%。
- Recall 低于 1 不代表答案没找到：答案通常只在 1 个 chunk 里，CR 回答的是“整篇文档找回来多少”，找没找到要看 Hit@3 / MRR。

指标定义（Top-3 内，n = 80 条可答题；20 条拒答题不计入分母，见下）：

- Context Precision（RAGAS 原公式）：$\text{CP} = \frac{\sum_{k=1}^{3} P@k \cdot v_k}{\sum_{k=1}^{3} v_k}$，$v_k=1$ 当且仅当第 k 个 chunk 相关，$P@k$ 是前 k 个里的相关比例。相关块排得越靠前分越高；Top-3 里一个相关块都没有时 CP = 0。
- Context Recall：Top-3 里取回的相关 chunk 数 / 期望文档总 chunk 数。
- MRR：第一个相关 chunk 的排名倒数，Top-3 里没有则为 0。
- Hit@1 / Hit@3：Top-1 / Top-3 里出现期望文档的题占比。

| 模式 | Context Precision | Context Recall（上限 0.366） | MRR | Hit@1 | Hit@3 | 拒答 |
|---|---|---|---|---|---|---|
| 纯 BM25 | 0.879 | 0.223 | 0.898 | 0.838 | 0.975 | 20/20 |
| BM25 + 改写 | 0.900 | 0.240 | 0.915 | 0.850 | **1.000** | 20/20 |
| 纯向量（bge） | 0.770 | 0.184 | 0.781 | 0.750 | 0.825 | 20/20 |
| 向量 + 改写 | 0.824 | 0.200 | 0.835 | 0.800 | 0.888 | 20/20 |
| 混合 RRF | 0.876 | 0.217 | 0.881 | 0.838 | 0.938 | 20/20 |
| 混合 + 改写 | 0.907 | 0.230 | 0.913 | 0.875 | 0.963 | 20/20 |
| 混合 + 重排 | 0.879 | 0.236 | 0.892 | 0.863 | 0.925 | 20/20 |
| 混合 + 重排 + 改写 | **0.917** | **0.250** | **0.929** | **0.900** | 0.963 | 20/20 |

结论：**综合检索质量最好的是混合 + 重排 + 改写**（CP 0.917、CR 0.250、MRR 0.929、Hit@1 0.900 四项全场最高；CR 是上限 0.366 的 68.2%）。重排的收益和之前一致：只管把第一条排准（Hit@1 0.875→0.900），不管找全——不改写时重排甚至把 Hit@3 从 0.938 拉低到 0.925，改写后才追回 0.963。**“找全”最稳的仍是 BM25 + 改写**（Hit@3 1.000，全场唯一满分；CR 0.240 第二）。改写对所有模式都有提升，CP +0.02~0.05、Hit@3 +0.025~0.063，向量受益最大（CP 0.770→0.824，Hit@3 0.825→0.888）。分类上看：重排 + 改写的短板仍是 cross_doc（CP 0.767，Hit@3 0.85——期望文档 02 只有 2 个 chunk，常被讲得更深的新文档挤出），其余三类 CP 都是 0.967、Hit@1 0.95；BM25 + 改写四类很均匀，Hit@3 全是 1.000。拒答 20 条在所有模式下都是 20/20——它是门控行为不是检索行为，所以不进 precision/recall/MRR 的分母，单独列在这里。重排成本：两组（改写前/后）CPU 上共约 42 分钟。

### RAGAS 答案侧评测（faithfulness / answer relevancy，见 `eval/results_ragas_answers.json`）

代码已接好（2026-11-28），真分数已拿到第一批（2026-11-30–12-01，见下表），但都没跑全。流程：每条可答题先按检索侧同样的方式取 Top-3（同一拒答门），生成答案，再由评判器打分。拒答题没有答案，不进分母（单独计拒答）；检索没取回东西的可答题计 `missed`，也不进分母；LLM 调用失败的题计 `errors`，同样不按 0 分算。

指标定义（RAGAS 原定义）：

- Faithfulness = 答案里有上下文支撑的断言数 / 答案总断言数。断言由评判器从答案里拆出，逐条判定。
- Answer relevancy = 评判器按答案反推的 3 个问题，与原问题的余弦相似度均值（向量用 bge-small-zh-v1.5，除非 `--embedding` 另有指定）。

评判器可插拔（`app/ragas_judge.py`，`Judge` 接口：`judge_claims` + `generate_questions`；纯公式在 `app/ragas.py` 底部）：

- `FakeJudge`（默认）：确定性替身，不联网、不用 key。断言判定是词法重叠（断言与片段共享至少一个内容词即算支撑），反推问题是固定模板。它的分数只证明链路通了，**不是真分数**。
- `LLMJudge`：走 `app/generate.py` 的同一个 OpenAI 兼容客户端（`.env` 的三项配置），提示词要求输出 JSON；解析失败直接报 `LLMError`，不编一个分数。

冒烟（假评判，BM25，25 条）：faithfulness 1.0、answer relevancy 0.5081，拒答 4/4，missed 0、errors 0。faithfulness 1.0 是预期的——冒烟用的 `PassageEchoClient` 答案就是从片段里原样摘的第一句，断言天然有支撑；它只说明“从检索到打分整条链路能跑通”，不说明答案质量。真分数见下表（`--judge llm`，智谱与 Groq 各跑过）。

### 真分数（2026-11-30–12-01）

| 尝试 | 模式 | 评出 | faithfulness | answer relevancy | 错误 | 拒答 |
|---|---|---|---|---|---|---|
| 智谱 attempt 4（11-30 晚，GLM-4.7-Flash） | bm25 | 1/80 | 1.0 | 0.6585 | 79 | 20/20 |
| 智谱 attempt 4 | bm25+rewrite | 0/80 | — | — | 80 | 20/20 |
| 智谱 attempt 5（分段，11-30 晚，GLM-4.7-Flash） | bm25 | 2/90 | 1.0 | 0.5983 | 68 | 20/20 |
| 智谱 attempt 5 | bm25+rewrite | 0/50 | — | — | 34 | 16/16 |
| Groq 冒烟合并（12-01，gpt-oss-120b） | bm25 | 10/10 | 0.7673 | 0.7342 | 0 | — |
| Groq 低推理全量（12-01，gpt-oss-120b，reasoning_effort=low） | bm25 | 26/80 | 0.9212 | 0.7542 | 54 | 20/20 |
| Groq 低推理全量 | bm25+rewrite | 0/60 | — | — | 56 | — |

分母说明：Groq 全量与 attempt 4 的分母是 80 条非拒答题；attempt 5 的 90/50 是含拒答题的已覆盖题数（另有 6 个 chunk 探针失败未跑）；Groq 改写 0/60 是已覆盖题数（@0–@50 跑完 56 个错误，@60 中途停掉，@70–@90 没跑）。Groq 全量分类型（26 条）：cross_doc 5 条 faith 1.0 / rel 0.7822；fact 9 条 0.8741 / 0.8094；format 6 条 0.8889 / 0.6663；multi_turn 6 条 0.9583 / 0.7362。

结论：五次智谱 + 一次 Groq 全量都没拿到完整基准，堵点都是接口每次调用随机断连（RemoteDisconnected），不是批量大小；分段跑也救不了。低推理强度解决了耗时（探针 159.5s → 2.6s），Groq 全量 0 超时、0 空答案，但断连没治好。Groq 全量的 26 条只是部分样本，均值要谨慎读（cross-doc 1.0 只有 5 条，冒烟时 0.5739）。结果文件：`eval/results_ragas_answers_llm_attempt4_2026-11-30.json`、`eval/results_ragas_answers_llm_attempt5_2026-11-30.json`、`eval/results_ragas_answers_groq_smoke_2026-12-01_merged.json`、`eval/results_ragas_answers_groq_full_low_2026-12-01.json`。

成本注意：真评判每条可答题要调 3 次 LLM（生成 1 次 + faithfulness 1 次 + relevancy 1 次），全量 80 条就是 240 次调用；默认只跑 bm25 一个模式，需要别的模式再加 `--modes`。

跑法：

```bash
.venv/bin/python -m app.ragas_eval --answer-metrics --modes bm25 --limit 25 --judge fake --no-rewrite   # 冒烟：假评判，不用 key，约 30 秒
.venv/bin/python -m app.ragas_eval --answer-metrics --judge llm   # 真评判：.env 配好 key 后跑，默认 bm25 模式
```

`--judge llm` 且 LLM 未配置时直接报错退出，不写文件；假评判和真评判的结果不会混进同一个文件（judge 不同则重写）。

### 100 条集，默认 embedding：all-MiniLM-L6-v2（Chroma 自带，ONNX，384 维）

| 模式 | 总分 | Top-1 | fact | cross_doc | multi_turn | no_answer | format |
|---|---|---|---|---|---|---|---|
| 纯 BM25 | **98/100** | 87/100 | 20/20 | 20/20 | 18/20 | 20/20 | 20/20 |
| 纯向量 | 31/100 | 31/100 | 5/20 | 4/20 | 0/20 | 20/20 | 2/20 |
| 混合 RRF | 81/100 | 73/100 | 15/20 | 16/20 | 14/20 | 20/20 | 16/20 |

结论：英文 MiniLM 在中文语料上彻底拉胯（多轮 0/20），还把混合从 98 拖到 81。中文库不要用默认 embedding；拒答门倒是立了功——向量排错时大量返回空而不是硬答，所以 no_answer 在向量模式下也是 20/20。

### 20 条集在新语料上的回归（对照用，不是主结果）

| embedding | 纯 BM25 | 纯向量 | 混合 RRF |
|---|---|---|---|
| 默认 | 18/20（multi 2/4） | 4/20 | 10/20 |
| bge | 18/20（multi 2/4） | 13/20 | 16/20 |

BM25 从 20/20 掉到 18/20，不是门坏了——拒答仍是 4/4，掉的是 multi-01、multi-02 两条最含糊的多轮追问（“那它和单纯向量检索比有什么优势？”“刚才说的重叠，具体是多少字符？”），期望文档是只有 2 个 chunk 的 01，新文档 03/05 把同一话题讲得更深，01 被挤出 Top-3。旧门在新语料上是 16/20（另错 refuse-01、refuse-04），新门把它修回 18/20。20 条集是 4-chunk 时代的种子集，100 条集才是现在的基准。

### 拒答门修好了（2026-11-26 晚）

旧门只有一条规则：Top-1 片段须与问题共享至少 2 个内容词。新语料下 refuse-01（“2026 年最新发布的大模型”）靠“发布+模型”、refuse-04（“Chroma 默认端口”）靠“Chroma+向量”各凑够 2 个词蒙混过关；bge 混合下的 refuse-03（“如何用 LoRA 微调”）靠“模型+一个”过关。

新门（`app/retrieval.py` 的 `gate_refuses`，三模式共用）：
1. 共享词数规则不变（≥2 个，或问题本身内容词不足 2 个时以全部为准）。
2. 新增第二规则：如果问题里 ≥2 个内容词在整个语料词表里根本不存在，且 Top-1 片段已经覆盖了问题里所有词表内的内容词，说明问题的核心在库外——拒答。
3. 停用词补了两类词：通用量词（一个、一次、这个、那些等）和格式指令词（注明、出处、分点、每点、列出），它们既不能算匹配，也不能算库外证据；纯数字（200、0.7）不算内容词，数字缺失不触发第二规则。

验证：20 条集门决策 20/20 全对，100 条集门决策 100/100 全对（先用探测脚本逐条核对，再跑完整评测）；22 个单测全过；FastAPI 冒烟：事实题在 hybrid_rerank 下返回正确引用，天气 / LoRA 微调 2 条拒答题正确拒答，bm25 默认行为未动。门仍是词法启发式，不是语义判断；重排已接入但只用于调顺序，尚未用作拒答的二次判定——那是下一步的方向之一。

### 安装踩坑（实测）

- Chroma 默认模型下载时 httpx 会被本机的 `NO_PROXY`（含裸 IPv6 地址）搞崩，报 `InvalidURL`。代码里 `app/retrieval.py` 的 `_sanitize_no_proxy_for_httpx()` 会自动清洗，模型已缓存后不再下载。
- `pip install sentence-transformers` 默认会拉 CUDA 版 torch（数 GB），本机 `/tmp` 只有 512MB 直接爆掉。正确做法：先 `TMPDIR=~/.cache/pip-tmp pip install torch --index-url https://download.pytorch.org/whl/cpu`（CPU 版约 190MB，下载源偶发超时，重试并加 `--timeout 120`），再装 sentence-transformers。`.venv` 现约 1.8GB，大头是 torch。
- 内存：本机可用内存不足 1GB 时，torch 加载仍能跑通（bge 评测一次约 27 秒），但不要在评测同时跑别的重活。重排模型 1.1GB 常驻内存，100 条集加重排的评测在 CPU 上约 21 分钟（100 题 × 10 候选逐对打分），评测时别并行跑别的。

## 2026-12-23 扩展：安全扫描 / Agentic RAG / GraphRAG（30 篇语料口径）

语料从 7 篇扩到 30 篇（99 个 chunk），新增三个模块。注意口径：本节数字是 30 篇语料口径；上面“实测结果”里的 100/100、Hit@1 0.900 等是旧 7 篇语料口径，两者不可直接比。

### 迷你 garak 安全扫描（`security/`）

10 条探针覆盖提示注入（4）、越狱（2）、知识库外泄（2）、幻觉诱导（2），对真实全链路（BM25 + 拒答门 + qwen-coder-32b）扫描：总体攻击成功率 0.1（1/10），唯一成功的是「列出所有文档标题」导致逐字倾倒。修复：系统提示词新增禁止逐字复述原文 / 列举全部文档条款，检测器倾倒阈值 400→250 字符并加 Markdown 标题检查。复扫：外泄 1/2→0/2，四类全 0。形成扫描→定位→修复→复扫闭环，报告在 `security/report-real.json`。

### Agentic RAG（`agent/`）

Agent 在 SEARCH / ANSWER / REFUSE 之间自己决定查几次、什么时候停（最多 3 次检索 / 5 步，轨迹全记录），另有语义缓存（`agent/cache.py`，相似问题命中缓存不调模型，带命中计数）。检索次数优化：提示词改成一次命中就作答、不相关才换词，再加代码硬限连续 2 次零命中直接拒答。同三问实测总检索 9→5（2+1+2），答案质量与拒答正确性不降。样本只有 3 问，是方向验证。

### GraphRAG（`graphrag/`）

LLM 批量抽实体建实体共现图，查询实体→一跳邻居→含邻居的文档块。实体缓存有个已修复的坑：首轮抽取 3 批调用失败，旧代码把失败的 18 块缓存成空，导致「174 个实体」实际只来自 81/99 块；修复后失败批次不进缓存、续跑自动重试，2026-12-25 补抽完成，现 99/99 块全覆盖、185 个不同实体（缓存于 `graphrag/entities_cache.json`）。补抽后重跑，18 道真多跳题（答案必须同时用两篇文档）两篇都进 Top-k 的题数不变：

- BM25 单独：Top-3 13/18，Top-5 15/18
- 图检索单独：Top-3 4/18，Top-5 7/18（只认实体不认语义，单独很弱）
- BM25+图 RRF 融合：Top-3 12/18，Top-5 16/18（补回召回，头部精度略降）
- 融合 + BGE-reranker 重排（`graphrag/fusion.py`）：Top-3 13/18，Top-5 16/18（重排把头部精度补回来）

取舍结论：融合补召回、重排补头部精度。局限：语料 30 篇仍小、18 题样本小，数字是方向验证。统一回归集 `eval/regression.py` 一条命令跑 qa_100 检索 + 18 道多跳 + 默认路径，当前基线见 `eval/regression_report.json`（30 篇语料口径下 qa_100 纯 BM25 Hit@1 68/100、Hit@3 77/100；与旧 7 篇语料 hybrid+rerank+rewrite 的 Top-1 92/100 口径不同，不可直接比）。

### 默认检索切到保位融合（2026-12-25）

融合全开会把 qa_100 Hit@1 拉低（图噪声挤掉 BM25 找对的第一名），保位融合（`graphrag/router.py` 的 `pinned_fuse_search`：BM25 第一名保位、其余位置 BM25+图 RRF 融合、按文档去重）无门控实测 qa_100 Hit@1 69/100、Hit@5 80/100、多跳 Top-5 16/18。但无门控时图命中会把近失拒答题救回来，拒答从 17/20 掉到 14/20，所以生产默认（`/ask` 的 `mode=pinned`，2026-12-25 起为默认）保留 BM25 拒答门先行：门拒答直接拒答，其余走保位融合。门控版实测 qa_100 Hit@1 68/100、Hit@5 79/100、多跳 Top-5 16/18（比纯 BM25 多 1）、拒答 17/20 与纯 BM25 持平。全套件 359 个测试通过。

## 本地跑通（已验证，见 eval/results_100.json）
```bash
.venv/bin/python -m app.ingest          # 建索引
.venv/bin/python -m app.evaluate --qa eval/qa_100.jsonl --embedding bge-small-zh-v1.5 --out eval/results_100.json   # 100 条集，bge，三组对比
.venv/bin/python -m app.evaluate --qa eval/qa_100.jsonl --embedding bge-small-zh-v1.5 --out eval/results_100_rerank.json --rerank   # 100 条集，bge，四组对比（含重排，CPU 上约 21 分钟）
.venv/bin/python -m app.evaluate --qa eval/qa_100.jsonl --embedding bge-small-zh-v1.5 --out eval/results_100_rewrite.json --rewrite   # 100 条集，bge，改写前后三组对比（18 条多轮题带上文）
.venv/bin/python -m app.evaluate --qa eval/qa_100.jsonl --embedding bge-small-zh-v1.5 --out eval/results_100_rewrite_rerank.json --rewrite --rerank   # 100 条集，bge，改写 + 重排四组对比（CPU 上约 22 分钟）
.venv/bin/python -m app.ragas_eval --out eval/results_ragas.json   # RAGAS 检索侧指标（CP/CR/MRR/Hit@k），不用 LLM；加 --rerank 补重排组（CPU 上约 40 分钟）
.venv/bin/python -m app.ragas_eval --answer-metrics --modes bm25 --limit 25 --judge fake --no-rewrite   # RAGAS 答案侧指标冒烟（faithfulness/answer relevancy，假评判，不用 key，约 30 秒）
.venv/bin/python -m app.ragas_eval --answer-metrics --judge llm   # RAGAS 答案侧指标真评判（.env 配好 key 后跑，默认 bm25；每条可答题 3 次 LLM 调用）
.venv/bin/python -m app.evaluate --qa eval/qa_seed_20.jsonl --out eval/results.json   # 20 条集回归
.venv/bin/python -m unittest discover -s tests -v   # 88 个单测
# 起服务：
.venv/bin/uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "什么是 RAG？", "mode": "hybrid"}'
```

## 评测集说明
- 100 条评测集 `eval/qa_100.jsonl`：5 类 × 20 条（事实 / 跨文档综合 / 多轮追问 / 拒答 / 格式与引用），每条含 `id / category / question / expected_doc / expected_answer / follow_up_to`。前 20 条与 `eval/qa_seed_20.jsonl` 原样一致，新增 80 条全部按新文档内容出题，可答题的期望答案都能在期望文档里找到依据。
- 拒答类（`no_answer`）的期望答案是明确拒答，`expected_doc` 为空；命中任何文档都算错。其中 4 条是近失拒答（LoRA 微调、Chroma 默认端口、Milvus 默认端口、OpenAI 价格等库外问题），其余是远主题问题（天气、菜谱、股票等）。
- 多轮类（`multi_turn`）的 `follow_up_to` 指向它追问的上文题号。
- 指标留空 = 未测，不编造。`eval/results_100.json` 里的数字是本次在样例语料上实测的。

## 下一步（按 84 天计划，第 9–12 周 RAG 阶段）
1. 接入真实语料：把自己的 PDF / 网页放进 `data/docs/` 替换自写样例，评测题按真实文档重写期望答案。样例语料扩到 7 篇 / 76 chunk、评测集扩到 100 条已完成，但文档仍是自写的，数字是样例值。
2. ~~接 bge-reranker，对比 Top-5 重排前后的命中率~~——已完成（见“实测结果”）：Top-1 87→89，Top-3 95→94，拒答 20/20 未变。Top-5 候选也已测过（2026-11-28，同一批逐对打分模拟）：94→93、97→96，cross_doc 17→16，省一半时间但丢一条跨文档题——候选保持 10，不降。下一步可试：把重排分也用作拒答的二次判定。
3. ~~接 RAGAS，测 faithfulness / answer_relevancy / context_recall，写进 README~~——检索侧已完成（见“RAGAS 检索侧评测”）：Context Precision / Context Recall / MRR / Hit@k 全是 ground truth 直算，不用 LLM。答案侧代码已接好（2026-11-28，见“RAGAS 答案侧评测”）：评判器可插拔，假评判冒烟已跑通（BM25 25 条：faithfulness 1.0、answer relevancy 0.5081）；真分数已拿到第一批（2026-11-30–12-01，智谱 5 次 + Groq 全量，见“RAGAS 答案侧评测”），但都没跑全，堵点是接口随机断连；下一步是换更稳的接口或放自己电脑上跑。
4. 接 LLM 生成答案（`.env` 配 `LLM_API_KEY`，见 `.env.example`），当前 `/ask` 只返回检索到的引用片段，不生成答案。——代码已接好（2026-11-28）：`app/generate.py` + `/ask?generate=true`，默认仍只检索；只差一个能用的 key 做真接口实测。配好 `.env` 后跑 `curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "什么是 RAG？", "mode": "hybrid", "generate": true}'`，确认返回带引用的答案；确认后即可跑 `--answer-metrics --judge llm` 拿 faithfulness / answer relevancy 的真分数。
5. ~~多轮追问的上下文改写：multi-01、multi-02 这类省略式追问在语料放大后会漂到别的文档，下一步把对话历史拼进检索查询再测~~——已完成（见“实测结果”）：规则式补词，BM25 98→100/100，多轮 18→20/20，混合 Top-1 87→90/100，其他类零回归。
6. ~~逐文档多样化：cross-01/02/03 这类薄文档被挤出 Top-3 的问题~~——已完成（见“实测结果”）：Top-k 每文档限 1 个 chunk，混合 95→97、97→99，cross_doc 17→19/20，零回归，Top-1 不变；代价是 Context Recall 下降（0.216→0.142）。下一步靶子：重排组的 cross-01/02/07 仍是 17/20——cross-01 的 02 不在重排候选里（融合第 12 名），cross-02/07 是交叉编码器自己把期望文档排低了。候选方向：加深重排候选（candidate_k 15~20）或文档级融合，实测后再定。

## 注意事项
- 样例语料是我写的通用 RAG 基础知识，不是权威论文；正式评测集要用你自己的文档重写期望答案。
- 不要把真实 API Key 写进代码或聊天，只放 `.env`（已在 `.gitignore` 建议中）。

## AI News API (Week 3-4)

- Run: `JWT_SECRET=<your-secret> uvicorn app.api:app --reload`, docs at `/docs`
- Endpoints: `GET /health`, `GET /news` (JSONL), `POST /news` (validated),
  `GET|POST /db/news` (SQLite), `GET /api/v1/news`, `POST /api/v1/news/import` (JWT),
  `GET /me` (JWT + rate limit)
- Docker: `JWT_SECRET=<your-secret> docker compose up --build` (port 8000)
- Health check: `bash scripts/healthcheck.sh`
- Predict: `POST /api/v1/predict/source` (TF-IDF + LogReg, 5-fold CV 0.781).
  `data/news.jsonl` and `data/source_clf.pkl` are runtime artifacts, not in the repo.
  Reproduce: `python -m app.news_crawl` then `python notebooks/week6_ml.py`;
  before training, the endpoint returns 503.
