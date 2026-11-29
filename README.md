# easy-llm-alignment

本项目为【跟着斯坦福动手学大模型系列视频】第二期[大模型后训练入门](https://www.bilibili.com/video/BV1NV8t6AE4T/)的配套代码。

## 项目结构

```
easy-llm-alignment/
├── notebooks/                      # 代码讲解文档
│   ├── 2_prompting/                # 提示词基线（2.4）
│   └── 3_grpo/                     # GRPO 训练与案例研究（3.2、3.3）
├── scripts/
│   ├── prompting_baselines.py      # 提示词基线：三种模板各跑一遍测试集，按格式/答案分类统计
│   ├── grpo_train.py               # GRPO 训练入口：同步权重、采样、更新、评估
│   ├── run_experiments.sh          # 四组 GRPO 实验的批量入口
│   ├── plot_grpo_results.py        # 把训练日志画成 3.3 节用的图
│   └── ...                         # 其他实验与分析脚本
├── utils/                          # 公共实现
│   ├── grpo.py                     # GRPO 损失、组内归一化、pass@k
│   ├── drgrpo_grader.py            # 答案判分（\boxed{} 与 <answer> 两种口径）
│   ├── vllm_utils.py               # vLLM 服务的启动、采样与权重同步
│   └── ...                         # 其他辅助模块
├── prompts/                        # 三个提示词模板
├── data/                           # 数据集
│   └── gsm8k/
├── results/                        # 整理后的实验记录：训练日志、案例统计与图，notebook 从这里读数
├── environment.yml
└── README.md
```

## 环境配置

使用 [vLLM](https://github.com/vllm-project/vllm) 作为本项目的推理引擎，vLLM 需要跑在 Linux 或 WSL 上。模型训练与 vLLM 推理共用一套环境。

```bash
conda env create -f environment.yml
conda activate alignment
```

> vLLM 与 flash-attn 只支持 Linux / WSL2。Windows 下创建环境时删掉 `environment.yml` 里的这两行，仅作客户端连接远程服务。

## 数据集

推理 RL 部分使用 GSM8K 数据集 `data/gsm8k/`。

## 实验

### 提示词基线实验

**方式一：服务端与客户端分开启动**

```bash
# 服务端（WSL 或 Linux 服务器）
conda activate alignment
vllm serve allenai/OLMo-2-0425-1B \
    --host 0.0.0.0 --port 8000 \
    --dtype bfloat16 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.9

# 客户端（同机的 WSL 或服务器，或者是本地 Windows）
conda activate alignment
python scripts/prompting_baselines.py
```

| 参数 | 说明 |
| --- | --- |
| `--host` / `--port` | 服务监听地址与端口，`0.0.0.0` 允许其他机器连接（需放行端口），端口要与脚本里的 `PORT` 一致 |
| `--dtype` / `--enable-prefix-caching` | bfloat16 加载，1B 模型约占 2 GB 显存；复用固定模板的 KV 缓存 |
| `--gpu-memory-utilization` | 显存占用上限：独占整卡取 `0.9`，共享卡按空闲显存下调 |

客户端与服务端不在同一台机器时，把脚本开头的 `HOST` 改成服务端 IP。

**方式二：脚本内拉起 vLLM**

```bash
# 修改 scripts/prompting_baselines.py 内参数
LAUNCH_SERVER = True   # 脚本自己拉起 vLLM
GPU = 0                # 用哪张卡

# 终端内运行
conda activate alignment
python scripts/prompting_baselines.py
```

### on-policy GRPO 训练

脚本 `scripts/grpo_train.py`，batch 与 PDF 4.3 一致（32 prompt × group 8 = 256 条回答）。先跑一遍冒烟，确认双卡、权重同步、采样、评估整条链路都通：

```bash
python scripts/grpo_train.py --policy-gpu 0 --vllm-gpu 1 --launch-server \
    --wandb-mode disabled \
    --num-rollout-steps 2 --n-train-examples 8 --n-val-examples 4 \
    --n-prompts-per-batch 2 --group-size 2 --max-tokens 64 \
    --gradient-accumulation-steps 1 --eval-batch-prompts 4
```

正式实验分四组（50 步探针、4 个 seed 的主实验、lr 扫描、提示词消融），配置都写在 `scripts/run_experiments.sh`：公共超参放在文件头，不需要的实验注释掉对应的 `run_exp` 即可。

```bash
mkdir -p logs
nohup bash scripts/run_experiments.sh > logs/grpo.txt 2>&1 &
```

单卡同跑要改脚本里的 `policy_gpu` / `vllm_gpu` / `vllm_gpu_util` / `vllm_kv_cache_bytes` / `weight_sync_backend`，每行末尾都写了单卡取值。

## 参考资料

- [CS 336 课程官网](https://cs336.stanford.edu/)
- [CS 336 课程回放（2026 春季）](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)
- [CS 336 课程作业文档](https://github.com/stanford-cs336)
