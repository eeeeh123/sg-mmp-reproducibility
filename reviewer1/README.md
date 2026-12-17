# Reviewer 1 返修补充包

第一阶段已核验 172 项任务和 318 个新增筛选探针。继续返修请使用[第二阶段说明](PHASE2.md)，无需重启下文的第一阶段计划。保持两个原研究问题，主评分沿用 v4 flexible。所有新增比较均为返修补充分析。

## 证据盘点与执行状态

| 项目 | 原证据与状态 | 后续动作与主要产物 |
|---|---|---|
| 01 评分可靠性 | 部分完成。原审计确认 52 文件、68,588 行，已有截断、续题及严格规则诊断。人工审核缺失 | audit 复核四模型 FP16、W4、SG 三种方法，后两种各三种子。人工填写后 review |
| 02 评价流程 | 部分完成。完整归档含 12 份标签 MCQ，只覆盖 FP16 和种子 41 的 W4、SG | archive 复用原预测。mcq 补另外两种子和三种变体，输出逐题转移、位置和交互区间 |
| 03 筛选贡献 | 需要补跑。已保存原排序、模块及三个训练子集。qkv_only 未用完同等预算 | screen 后 allocation，比较固定模板、均匀整层和新子集，按种子与 W4、原 SG 配对 |
| 04 随机与结构对照 | 六组 174 份随机结果已归档。结构对照只有 41。TaCQ 两个 Qwen 各三种子 | archive 输出分布及分辨率。structured 补 97、193 的 QKV 优先和 Hessian 对照，不增加随机抽样 |
| 05 部署 | 部分完成。四模型各四方法已有十个服务进程块、质量、显存、启动及打包日志 | deploy report 读原始块。完整 HF 转换耗时需单独测量。限定当前后端和工作负载 |
| 06 筛选成本 | 原始 split 文件有每次评估耗时，缺完整端到端计时 | 复用原探针成本，新筛选另存总时长与一次性 GPU 占用时间 |
| 07 统计目标 | 已有按种子结果。v4 analyze.py 的 hierarchical_seed_example_bootstrap 在各种子内独立抽题 | 新报告单列固定三种子题目区间和交叉重抽区间。保留 TaCQ 旧口径 |
| 08 配置 | 有锁和快照，模型上下文及模板需本地模型文件 | archive 导出 config.csv。缺失项须在服务器补齐，预训练重叠未知 |
| 09 图表 | 需刷新表格和图注 | transitions、random、placements、observed_seeds、pareto 等 CSV，见下方 |
| 10 探索性 | 已有结果，无需再推理 | 下方给出正文与图注边界，尚未改写论文 |

## 需要补跑多少

不用启动原 v4 全流程。只读预检覆盖 246 份生成文件和 12 份 MCQ 文件。原主实验、174 个随机配置、种子 41 的两组结构对照、原 MCQ 和 TaCQ 不重跑。原有的十块部署性能测试不重跑。

| 增量阶段 | 四模型合计 | 依赖 |
|---|---:|---|
| screen | 4 个任务，合计 318 次 256 题评估 | 可单独运行 |
| allocation 的 fixed 和 uniform | 23 份完整生成 | SmolLM2 uniform 种子 41 复用 random_18 |
| allocation 的 alternate | 最多 11 份完整生成 | 完成 screen 后重新打印计划，按 W8 模块集合和种子去重。SmolLM2 种子 41 的整层放置必有旧结果 |
| structured | 16 份完整生成 | 仅种子 97 和 193 |
| mcq | 100 份评分 | 16 份补齐标签评分，84 份为三种新评分或扰动条件。无自由生成 |

每份为完整的 1,319 题。清理测试仅使用临时文件和模拟模型输出。正式 GPU 运行、显存容量与原始模型文件哈希仍需在服务器验证。

## 服务器准备

使用独立的 Linux v4 工作副本。使用 GitHub 的 reviewer1-supplement 分支，reviewer1 应和 experiments、ptq 并列。所有命令都在这个根目录执行。不要在上一级旧项目运行。沿用该副本 requirements-server.txt 与原 v4 环境。仅做离线报告需要 Python 3.10+、NumPy 和 v4 protocol.py。

原始证据优先使用 zenodo_upload_v2.0.0/sg-mmp-revision-full-v4-results-v2.0.0.tar.gz，归档内部已带 experiments/revision_full/outputs 前缀。以下仅用于全新副本，已有完整 outputs 的服务器跳过解包。不要合并覆盖旧目录。

```bash
A=/path/to/sg-mmp-revision-full-v4-results-v2.0.0.tar.gz
D=/path/to/incoming/deployment_value_10/20260910_184019
echo "a438682290002fc971d1fc3a788e23e27472f9b3e4b107fb09681a8e30bc84e9  $A" | sha256sum -c - &&
  test ! -e experiments/revision_full/outputs && tar -xzf "$A"
```

GPU 阶段还需四个模型的原始 revision、tokenizer、dataset_snapshot_manifest.json 所指 Arrow 文件及原 WikiText 缓存路径。权重和精度库不在本补充包中。按 v4 预检核对模型文件哈希。使用原批量 4、MCQ 批量 2、贪心生成上限 256、WikiText 128×2048 和校准种子 41、97、193。原状态库可用 REVISION_FULL_STATE_DIR 指向，需配套原 state_metadata。若有效状态缺失，server.py 会用相同种子重建到 reviewer1_runs/states，不修改原状态。预留足够空间，按模型串行执行，同一目录不要并发写。原 v4 可能在 outputs 下创建运行锁和空目录。

## 在服务器启动

在已有 v4 归档和模型的 Linux 服务器上，先更新返修分支并确认输入完整。以下示例沿用项目的服务器路径。全新副本请先按上节解包。不要执行 v4 的 prepare --force 或原全量计划。

```bash
cd /data/experiment/LQ/sg-mmp-reproducibility
git fetch origin && git switch reviewer1-supplement && git pull --ff-only origin reviewer1-supplement
source server_env.sh
python -B -m unittest discover -s reviewer1 -v
python reviewer1/launch.py
```

最后一行只预览。当前还没有 policy.json 时，预览将 alternate 标为延后。正式启动器会先执行 preflight 的本地输入核验，包括权重、Arrow 哈希和原始归档。通过后按模型逐一执行 screen，再按校准种子 41、97、193 依次完成选层、结构对照和 MCQ。每个种子结束时强制复核结果与清理记录，失败即停。四模型单 GPU 后台启动命令如下。

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -u reviewer1/launch.py --execute >> logs/reviewer1.log 2>&1 < /dev/null &
echo $!
tail -f logs/reviewer1.log
```

也可先用 `python -u reviewer1/launch.py --models qwen05 --execute` 跑一个模型。命令正常结束会打印 `Reviewer 1 inference verified.`。若中断，确认旧进程已退出，再执行同一启动命令。已完成的筛选和逐题结果会先验证，自动跳过已完成的任务。不要把预览输出直接交给 Shell，也不要同时运行同一模型的两个任务。启动器只负责本轮增量推理，报告、人工核验和可选的 GGUF 补时分别执行。

## 双卡断点续跑

先在现有服务器仓库检查旧进程。更新代码不会改变已启动进程的调度逻辑。正在评测、建库或写盘的任务应先完成。旧版若一直等锁或等内存，请先核对 PID、两份日志和锁持有者。确认旧进程已退出后再更新和续跑。不要删除 `ram_builder.lock`、重建协议锁、清空输出目录或执行原全量计划。

```bash
cd /data/experiment/LQ/sg-mmp-reproducibility
pgrep -af 'reviewer1/(launch|server)\.py|experiments/revision_full/run\.py'
lslocks --notruncate -o PID,COMMAND,TYPE,MODE,PATH | grep -F ram_builder.lock
free -h
df -h .
tail -n 6 logs/reviewer1_gpu{0,1}.log
```

下列命令只更新代码、运行 CPU 测试和检查断点。保留服务器自己的 `server_env.sh` 和所有数据目录。检查输出中的 `screen probes` 依次对应种子 41、97、193，包含每个分片的一次基线评测和逐层探针。`complete` 是已完成的本轮文件数，`partial` 是可从完整批次继续的文件数，`reused` 是可复用的归档结果数。`pending` 和 `deferred` 分别是尚未生成和需要等新筛选策略确定的文件数。任何校验失败都应先保留现场并核查。

```bash
git fetch origin && git switch reviewer1-supplement && git pull --ff-only origin reviewer1-supplement
source ./server_env.sh
export REVISION_FULL_MAX_CONCURRENT_RAM_BUILDERS=1 REVISION_FULL_MIN_AVAILABLE_RAM_GIB=24
export REVISION_FULL_RAM_BUILDER_WAIT_POLL_SECONDS=30 REVISION_FULL_RAM_BUILDER_WAIT_TIMEOUT_SECONDS=3600
CUDA_VISIBLE_DEVICES="" python -B -m unittest experiments.revision_full.test_ram_builder experiments.revision_full.test_stage_memory -v &&
CUDA_VISIBLE_DEVICES="" python -B reviewer1/preflight.py --local-inputs --check-resume
```

全部通过后，在同一终端按原分工启动。仅停了一组时只恢复该组。`--preserve-existing` 会保留启动前已有本轮 .pt 或待完成清理凭据的整个种子，连同该种子续跑生成的新状态，清理阶段仅做校验。其他种子仍按下节的规则回收本轮新建的可重建中间状态。预留相应磁盘空间。使用追加日志保留历史输出。

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -u reviewer1/launch.py --models gemma2 qwen15 --preserve-existing --execute >> logs/reviewer1_gpu0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 nohup python -u reviewer1/launch.py --models smollm qwen05 --preserve-existing --execute >> logs/reviewer1_gpu1.log 2>&1 < /dev/null &
tail -n 8 -F logs/reviewer1_gpu{0,1}.log
```

建库前先读取 Linux 的 `MemAvailable`。达到 24 GiB 才尝试非阻塞加锁，拿锁后再查一次，不足即解锁。系统内存和锁等待合计最多 3600 秒，可以用正数配置。旧环境变量中的超时值 0 映射为 3600 秒。实际建库耗时不受排队超时限制。不要凭单进程 RSS 降低门槛。

| 日志 | 判断和操作 |
|---|---|
| `ram_builder_memory_wait` | 尚未持锁或复查失败已释放锁。核对 `available_ram_gib`、`required_ram_gib` 和 `reason`。若为 `mem_available_unknown`，检查 /proc/meminfo |
| `ram_builder_lock_wait` | 同一时刻有其他任务在建库。结合 `lock_owner_pid`、`lslocks` 和另一路日志判断进度 |
| `ram_builder_acquired`、`ram_builder_released` | 已通过内存检查并开始建库、正常完成后解锁。构建中可看 `calibration capture`、`GPTQ layer`、`BANK layer` |
| `ram_builder_timeout` | 等待任务非零退出。先查其他进程和内存占用，资源恢复后重新检查断点，只启动中断的一组 |

## 中间状态清理

默认自动清理仅针对 `reviewer1_runs/states/<模型>/<种子>/` 中本轮可重建的 .pt。保留同名 JSON 元数据、所有逐题结果、筛选记录、策略和清理凭据。借用的 v4 状态、REVISION_FULL_STATE_DIR 指向的目录及原模型均不清理。不要将以上目录映射到返修状态目录。路径重定向、硬链接或同一模型并发写入会触发保护。

| 状态 | 释放前的必要证据 |
|---|---|
| 各 split 的筛选权重 | 新子集与种子、模型及数据身份一致，恰好一个基线和每层一条有效探针。中断后可仅凭完整探针重建排序 |
| fixed、uniform、alternate 及新增结构对照 | 策略模块、参数加权位宽、逐题题号、原文、答案和重解析的正确性通过检查，共 1,319 题 |
| gptq_w4、sg_mmp | 同模型、同种子的 label、text、rotate、distractors 四个条件全部通过检查，种子 41 的 label 复用 v4 |
| precision_bank | 同模型、同种子的所有依赖结果重新验证，已清理的本地状态有匹配的校验凭据，复用结果可追溯 |

本地状态在首次使用前登记 SHA-256。删除前核对文件大小、摘要、元数据和依赖结果，先持久化待清理凭据，再删除确切的 .pt 文件，最终记录释放字节和时间。凭据位于 `reviewer1_runs/lifecycle_receipts/<模型>/<种子>/`。中断后可重进清理完成待提交记录。若输出或凭据校验失败，保留相关状态并检查异常，切勿手工删除整个 states 目录。筛选耗时不计入校验及清理 I/O。

```bash
# 预览单模型、单种子。省略 --seed 会检查该模型全部种子
python reviewer1/server.py cleanup qwen05 --seed 97 --dry-run
# 只回收已满足条件的中间权重
python reviewer1/server.py cleanup qwen05 --seed 97
# 整个模型结束后，检查所有结果及清理凭据，缺项返回非零
python reviewer1/server.py cleanup qwen05 --require-complete --dry-run
```

单任务调试可给 screen、generate、mcq 添加 `--keep-states`，该次命令不会清理。后续再次使用默认启动器时仍会回收符合条件的状态。核验、计算哈希和回收需要一定磁盘 I/O，需保留一个精度库和当前配置、元数据及结果的空间。

## 离线检查和汇总

```bash
python reviewer1/preflight.py
# 以下两项需要完整服务器环境，均不加载模型推理
python reviewer1/preflight.py --local-inputs
python -B -m unittest discover -s reviewer1 -v
python reviewer1/report.py audit reports/audit
python reviewer1/report.py archive reports/archive
python reviewer1/deploy.py report "$D" reports/gguf --logical reports/archive
```

报告目录必须全新。report.py 写完会留下 COMPLETE。每个输入须有唯一的 0–1318 题号，匹配版本和数据快照。原始逐题文件保留在归档，新增生成及 MCQ 在 reviewer1_runs/results，筛选在 reviewer1_runs/screens。中断后重新打印计划，完整批次前缀可续跑，筛选按已记录层续跑。若断在半个批次或存在残缺行，先备份该文件再恢复至最后完整批次。续跑的筛选总墙钟标为空，保留逐探针累计时间。不要用旧版五块 analysis JSON 替代十块原始记录。

**人工核验**　audit 输出含原文的逐题 JSONL、coverage、agreement、parser_effects、gemma_strict 和 manual.csv。各模型、方法、种子内按数值冲突、覆盖冲突、共同缺失、共同一致分层，前两层各最多 10 条，后两层各最多 4 条。保留原始清单，在副本中标注，建议先隐藏 gold、correct 和各预测列。只判断首题明确表达的最终答案，填无千分符数字、NONE（未作答）或 UNCLEAR（歧义），notes 记录理由。保留所有行与抽样权重。按文本导入 CSV，避免表格软件自动转换数值。审核后执行

```bash
python reviewer1/report.py review reports/review --manual reviewed.csv
```

人工错误率按各层总体量/样本量加权，分母为可判读且该规则提取出数值的记录，UNCLEAR 单列。错误提取和模型算错要区分。自动 missing 表示首题无数字，malformed 表示有分隔符却不满足严格格式。truncated 沿用达到 256 且未以 EOS 结束的原标记，不能据此认定最终答案丢失。flex 在 Question: 或结束标记前取末次匹配，strict 取首个严格 #### 数字，hybrid 无分隔符时回退 flex，cue 优先显式答案语句。多数字、尾部解释与去掉续题保护后的预测变化单列。准确率与原字符串评分一致，规则间数值一致率以双方都能解析为分母。Gemma 7.42% 的原分母含 W5/W6 共 13 份，不能套用到七份核心文件。审稿人所列 +3.39 与 −1.06 个百分点是待复核的原结果。若合理规则下方向不稳定，摘要和结论按模型、规则限定。

## 分阶段补跑

plan.py 仅打印命令，不提交任务。每次选一个模型，取值 qwen05、qwen15、smollm、gemma2。先运行打印出的 screen 命令，确认 policy.json 完整后重新打印 allocation 计划。提前打印时会明确延后 alternate。各阶段可单独排队。

```bash
M=gemma2
python reviewer1/plan.py screen "$M"
python reviewer1/plan.py allocation "$M"
python reviewer1/plan.py mcq "$M"
python reviewer1/plan.py structured "$M"
```

单任务示例，勿和计划重复提交

```bash
python reviewer1/server.py screen gemma2
python reviewer1/server.py generate gemma2 --variant fixed --seed 41
python reviewer1/server.py mcq gemma2 --variant gptq_w4 --mode text --seed 97
```

四模型对应阶段全部齐备后分别汇总。allocation 报告同时要求 structured 的两组补跑。

```bash
python reviewer1/report.py allocation reports/allocation
python reviewer1/report.py mcq reports/mcq
```

**选层协议**　固定所有合格 Q/K/V 为 W8，其余默认 W4。设原 SG 选 k 层。fixed 按 O、gate、up、down 各自依次从第 0、k、2k、3k 层开始循环升级 k 个模块。uniform 在 k 个等宽区间中心升级整层。二者不读取敏感度分数。alternate 从 GSM8K train 排除前五示例和原三组筛选题，以 20261214、20261215、20261216 无放回抽取三组互斥的 256 题。沿用对应校准状态，每组评估一次 FP16 和 L 次单层 W4，按平均名次升序、平均降幅降序、层号升序贪心选择，逻辑上限 5 bit。三种新增策略都核验与原实际参数加权位宽差 ≤ 1e-6。原结构化模块对照沿用 0.01 bit 容差。筛选成本为 3(L+1) 次模型–子集评估，排序约 O(3L log L)，模板本身未优化。原探针累计时间和新筛选含必要建库、载入及探针的总时间分别报告。单 GPU 小时为占用墙钟估算，非内核活跃时间。未测得稳定加速时不推算摊销。

**MCQ 协议**　label 保留原标签似然；text 的五个示例回答改为完整数值选项，对各候选完整文本取每 token 平均条件对数似然。rotate 将目标选项循环左移一位，distractors 固定正确位置并反转三个干扰项，均用原标签评分。报告全部条件，即使 text 的 FP16 表现没有改善。switches 比较选项内容而非字母。transitions 的 11、10、01、00 依次表示保持正确、退化、修正、保持错误，pp 为量化减 FP16。interaction 的降幅定义为 FP16 减量化，再取生成减 MCQ。joint_fp 在两种流程的 FP16 联合对错层内比较同一批题。只解释具体评价流程，不能推断内部推理机制。

**部署补时**　原 build_logs 可提取 llama-quantize 的 total time，多个记录时留空待核。HF 转换用原转换虚拟环境和登记的 converter，独立生成新文件并核对 SHA256。此步骤需要额外磁盘空间。四模型分别执行后再汇总

```bash
python reviewer1/deploy.py convert "$D" timings/qwen05 --model qwen05 \
  --source models/Qwen2.5-0.5B --python /path/to/convert-venv/bin/python \
  --converter /path/to/llama.cpp/convert_hf_to_gguf.py
python reviewer1/deploy.py report "$D" reports/gguf_timed --timing timings --logical reports/archive
```

共享 FP16 转换和各方法打包耗时分列。startup_seconds 指进程启动至服务就绪，含初始化。loaded 与 peak 分别给整卡占用和相对启动前增量。每个进程块内取五次并发 4 的中位数，十块配对对数比重抽 10,000 次。Pareto 按准确率、真实文件 GiB、整卡峰值 MiB、吞吐量点估计标记支配关系。重点报告 Qwen2.5-0.5B 原 Q5 高 2.73 个百分点的代价权衡。独立区分 GGUF 的 Q4_0/Q5_0/Q8_0 与逻辑 GPTQ/W8。没有第二负载验证，不作普遍部署优势声明。

## 论文表格与论断边界

- 摘要、结果、结论的估计目标统一为三个已观察校准实现的平均表现。item95 固定种子集合、按题配对抽样。crossed95 另重抽种子，各种子共享题目索引，10,000 次百分位区间，用作校准敏感性分析。三种子不支持对所有可能校准状态作强推断。
- Recovery 定义为同条件 SG-MMP 减 GPTQ-W4 的准确率百分点差。Table 3 从 transitions 取 label、all、gptq_w4 的两个绝对准确率。Figure 6 横轴、纵轴分别标注各自 95% 边际区间，不当作联合区域。
- Figure 4 同列 n、位宽容差、原始排名与并列数。加一经验检验可达 k/(n+1)，最小值 1/25 或 1/31，均高于 0.05/6，理论上至少 119 次才有机会通过首阶。SmolLM2 的 24 个单层位置包括 SG 第 10 层（零起算），同策略位于配置索引 22，排名仅作描述。不可由未显著推断等效或由名次证明优越。
- TaCQ 为共享后端适配版，使用同期 SG 逐题配对。tacq.csv 同列固定三种子、按题符号翻转的 Holm P 值与交叉区间。Qwen2.5-1.5B 的 0.0072 不单独突出。若新对照无一致优势，将 SG 定位为任务准确率探针结合固定模板的启发式分配。
- 跨任务仅种子 41，混合准确率和 TruthfulQA bleu acc，属描述性结果，超过 FP16 不代表推理或真实性改善。部署图注写明 Qwen1.5B 和 SmolLM2 在查看初步结果后从五个进程块追加到十个，质量题未重跑。
