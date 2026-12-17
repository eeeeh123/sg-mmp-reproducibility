# Reviewer 1 第二阶段

第一阶段已结束。保留原始 v4、reviewer1_runs 和人工审核目录。以下仅在服务器 v4 仓库根目录运行。phase2.py 和 timing.py 缺省只预览，phase2_report.py 仅读取输入并向新目录写表。没有自动串接的 GPU 阶段。原流程、主评分、第一阶段筛选和统计种子不变。此阶段不读取人工标注或 AI 标签。

## 修订后的选择协议 v2

已有 a2352f8 开发集的服务器，先在仓库根目录执行以下只读核验。没有旧版实验的新安装可直接从第 1 节开始。

```bash
python -B reviewer1/phase2.py audit
```

核对训练与测试快照、逐题题面及选项、正确值和位置、示例、开发集隔离、v1 协议与冻结证据、三种提示全文及旧版最终提示重建。按模型打印旧版未约束首选 token 的 ID、解码文本与频数。题面去重忽略大小写并合并空白，不能排除语义近似题或预训练重叠。构造干扰项按正确数值距离取样，候选分布可能提供线索。

v1 最终提示末尾有独立空格，掩码只允许裸字母。v2 以冒号结束提示，按完整上下文验证带前导空格的单 token 标签。示例的可见文本不变。聊天模板已含 BOS 时避免再次添加。outside_mask_rate 是全词表首选 token 不在四个合法 ID 中的比例。另存首选 token 文本与四项概率和，条件表中 mean_legal_mass 是后者的均值。强制选择的无效率必然为零。

保留旧目录与 decision.json。存在旧 dev.json 时需旧冻结证据完整，dev 自动复用三个 raw 模型的基线和解题文本，只重算最后一步，timing_scope 为 final pass only，不可作端到端耗时。Gemma 因 BOS 修正重做开发集三种模式。正式测试只增加 choice，原始标签、文本及 content 对照沿用 v4 编码，包括历史 Gemma 的 BOS 设置，跨流程差值无法单独归因于约束。仅 v2 的新门槛结果可授权 full。报告使用新目录，保留旧报告。

## 1　先做 FP16 开发集

```bash
cd /data/experiment/LQ/sg-mmp-reproducibility
conda activate LQ-sgmmp
git switch reviewer1-supplement && git pull --ff-only origin reviewer1-supplement
source server_env.sh
python -B -m unittest discover -s reviewer1 -v
python -B reviewer1/preflight.py --check-resume
python -B reviewer1/phase2.py dev
```

确认第一阶段四个模型均无 partial、pending、deferred，且无重复进程后自行启动。下例只启动开发集，不做完整测试。若中断，原命令会重新校验并跳过已完成批次。

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -B -u reviewer1/phase2.py dev --execute >> logs/phase2_dev.log 2>&1 < /dev/null &
echo $!
tail -f logs/phase2_dev.log
```

- 种子 2026121701，从 GSM8K train 排除前五示例、两轮六组筛选题和与这些集合或 test 题面重复的行，余下题面去重后抽 128 道。匹配题面时忽略大小写和空白差异。候选来自排除示例与开发题的训练答案，按 v4 最近值规则构造，正确位置各 32 题。四个模型在相同 128 题上分别运行标签似然、完整数值每 token 平均对数似然、约束生成。合计 1,536 次题目与流程组合。开发集标签和文本基线不能拿测试集结果代替。
- 约束生成沿用五个训练示例、题面和候选，补示例解题过程与选择指令。先贪心生成最多 256 个 token，去掉首个停止标记及其后内容，附加 Final choice 提示，然后在四个单 token 标签上作受限贪心解码。任何标签不能单 token 编码即报错。记录实际提示、生成原文、二次提示、四个分数和未约束最高分 token。最终无效率由硬约束决定，另报掩码前最高分不在允许集合的比例，二者含义不同。不能用这项比较单独识别推理机制。
- MCQ 批量 2。计时包括组装提示、分词、推理与 GPU 同步，不含模型加载和写盘，首批含预热开销，批次时间均摊。标签和文本均使用第一阶段评分函数。每批原子写入 JSON，含协议摘要和结果校验值。跨模型可用 --models 指定不重叠的模型组，不能对同一模型并行。所有新输出在 reviewer1_phase2/v2，不能改写旧计划或混用不同版本结果。

四模型开发集完成后，人工执行以下命令记录决策。首次执行会锁定开发集证据及决策，后续重新核验。

```bash
python -B reviewer1/phase2.py freeze --execute
python -B reviewer1/phase2_report.py dev reports/phase2_v2_dev
```

**预先指定的工程筛选条件。** 每模型分别减去该模型两个基线中的较高准确率。四模型等权平均差至少 +3 个百分点，至少三模型严格改善，正确位置分组准确率极差的四模型均值不高于标签基线，且约束输出无非法标签。采用这些条件以避免仅微小波动或单模型改善触发扩展，不能解读为显著性检验或 MCQ 已经达到高水平。不得在观察结果后修改条件重试。decision.json 中 passed 为 false 时记录负面结果，跳过第 3 节。第 2 和第 4 节独立。

## 2　干扰项内容敏感性

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u reviewer1/phase2.py content --execute
python -B reviewer1/phase2_report.py content reports/phase2_content
```

仅做四模型 FP16，复用 v4 原始标签预测，完整 1,319 题。保持五示例、题面、标签评分、正确值和正确位置不动。排除所有原始选项的数值及其等价写法，从训练答案池按与正确值距离选第 1、5、10 近值，以 2026121702 加 doc_id 打乱。数值接近作为可混淆性代理，未验证所有候选都符合题意。旧 distractors 只调换干扰项顺序。新内容下错误选项本来就不同，报告标签切换、对错转移和配对差值，不把换答案文本的比例当作位置敏感性。

## 3　仅通过开发集筛选后才可执行

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u reviewer1/phase2.py full --execute
python -B reviewer1/phase2_report.py full reports/phase2_v2_fp16
```

先检查完整 FP16 四模型结果。若决定加入量化对照，以下命令在验证全部 FP16 后只补 W4 与 SG，种子 41、97、193。仅执行新评分流程。原始 v4 权重状态若仍有效则只读借用。第一阶段无保留张量时需用原校准与原选层重建临时状态，不重算筛选或既有预测。保留单构建器、24 GiB 下限与有限等待。

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u reviewer1/phase2.py full --quant --execute
python -B reviewer1/phase2_report.py quant reports/phase2_quant
```

临时状态在 reviewer1_phase2/v2/scratch。失败时保留，只有两个方法完整批次、状态元数据及摘要复核后才写 verified.json 并释放第二阶段私有张量。原状态、样本和 receipts 均不删除。若出现哈希不一致，停止并检查备份。不要删除锁、结果、协议或凭据以绕过检查。归档请排除 *.pt 和 *.tmp，保留全部 JSON、代码版本和日志。

## 4　GGUF 独立计时

需要原部署清单根目录 D（含 manifests/artifacts、manifests/build_commands），原始 GGUF 文件、登记的转换环境及同提交共享库版 llama.cpp。若服务器未保留部署归档，请先提供清单，不能用其他 GGUF 替代。脚本默认使用登记路径，支持 --repo、--python、--artifacts，后者为含模型键子目录的 GGUF 根目录。避免与其他 GPU 工作并发。为一次临时 FP16 GGUF 预留磁盘空间。

```bash
D=/data/experiment/LQ/sg-mmp-reproducibility/experiments/deployment_gguf/outputs
test -f "$D/manifests/build_commands/qwen05/fp16.json" && python -B reviewer1/timing.py "$D" timings/phase2 --stage both
```

确认路径正确后再执行。--stage load 或 convert 可拆开。可按 --models 分模型使用各自的新输出目录。没有 GSM8K、服务启动或吞吐重测。

```bash
CUDA_VISIBLE_DEVICES=0 python -B -u reviewer1/timing.py "$D" timings/phase2 --stage both --repeats 3 --execute
```

- 每模型共享 HF → FP16 GGUF 转换只计一次系列，计子进程启动至正常退出。原模型、转换脚本和新 GGUF 均核对 SHA256。哈希和删除私有临时文件在计时区间外。
- 加载按 FP16、Q4、Q5、SG 分开，每次新进程调用 llama_model_load_from_file。计时从调用前至 API 返回，不含后端初始化、上下文、KV、服务就绪、卸载或推理。沿用全部 GPU 层、load mode none、lazy mode off，检查卸载到 GPU 的层数。编译需 g++ 和 build/bin 内的共享库。只接受登记提交，另存实际库哈希。
- 每项额外预热一次，默认正式三次，保留原始记录、均值、中位数、样本标准差、范围及设备与软件信息。读文件与预热后尽量暖缓存，不清空系统页缓存，不保证全部驻留。原 quantize_log_s 与 startup_seconds 继续单列。timing.csv 仅在完整成功后生成。

## 5　论文素材及意见对应

```bash
python -B reviewer1/phase2_report.py paper reports/paper_phase2 --base reports
```

base 目录应有已有 allocation、mcq、archive、audit、gguf 五个报告文件夹，可在本地执行，无需服务器计算。输出 matched.csv、cost_gain.csv 及现有结果表。fixed 包含固定 Q/K/V 与角色补齐策略。恢复比例用未舍入均值之比，不能解释为 Q/K/V 的因果贡献。所有新阶段分别使用独立报告目录，COMPLETE 表示该报告写完。

|意见|可用材料或后续增量|结论边界|
|---|---|---|
|1|mcq_transitions、mcq_joint_fp、mcq_positions、mcq_interaction、phase2_dev、phase2_content、条件通过后的 phase2_quant|固定流程对比，未识别推理机制|
|2|matched、cost_gain、allocation/ranks|不证明排序普遍占优|
|3|archive_random、archive_tacq、matched|说明 Holm 分辨率，区分适配版与原生|
|4|audit_parser_effects，人工审计另行进行|本阶段不生成或读入任何人工标签|
|5|gguf_pareto、gguf_sg_comparison 和新增 timing.csv|区分逻辑量化与 GGUF，限定工作负载|
|6|allocation_screen_cost、cost_gain|3(L+1) 个探针，排名 O(3L log L)，未量化排序回本周期|
|7|item95、crossed95|固定三种子的题目区间与另重抽种子的敏感性区间，10,000 次配对抽样|
|8|archive_config|保留版本、示例、模板及预训练重叠未知说明|
|9|mcq_items、mcq_transitions、matched|Recovery 为 SG 减 W4 的百分点差，图 6 标注边际区间|
|10|gguf_pareto 的 expanded_after_inspection|披露追加进程块，跨任务限种子 41 的描述性结果|
