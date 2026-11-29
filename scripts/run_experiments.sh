#!/bin/bash
# GRPO 实验脚本：公共超参写在文件头，各组实验用 run_exp 逐行给出
# 用法（Linux 服务器 / WSL）:
#   nohup bash scripts/run_experiments.sh > logs/grpo.txt 2>&1 &
#   PYTHON=~/anaconda3/envs/vllm/bin/python bash scripts/run_experiments.sh   # 指定解释器
# 默认跑全部 4 组，不需要的自行注释掉对应行；执行顺序 = 文本顺序。
set -uo pipefail   # 不加 -e：一条 run 挂了不该连带放弃后面整组

cd "$(dirname "$0")/.." || exit 1
PYTHON=${PYTHON:-python}                                 # 解释器，默认用 PATH 里的 python
PYTHON_DIR="$(dirname "$(command -v "${PYTHON}")")"      # vllm_utils 会用 shell 调 `vllm`，把它所在目录加进 PATH
[ -d "${PYTHON_DIR}" ] && export PATH="${PYTHON_DIR}:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID                      # 按 PCI 顺序枚举，混插不同型号时卡号才和 nvidia-smi 一致
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 减少显存碎片，训练与推理共卡时必需
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}               # 权重已缓存，跳过下载；首次跑设 0
export TOKENIZERS_PARALLELISM=false                      # 关掉分词器的多线程告警
export PYTHONUNBUFFERED=1                                # 日志实时刷出，nohup 时也能看到进度
export WANDB_BASE_URL=https://api.wandb.ai               # wandb 0.31 默认打到 forge.coreweave.com，指回官方
export WANDB_SILENT=true                                 # 不打印 wandb 的额外提示

# ========== 公共超参 ==========
# 各组实验共用；某组要换值就在 run_exp 末尾追加同名选项（后写的覆盖前面的）
data_dir=data/gsm8k                       # GSM8K 目录，含 train.jsonl / test.jsonl
model_id=allenai/OLMo-2-0425-1B           # 基座模型，训练与 vLLM 共用
prompt_mode=r1_zero                       # 提示词模板：r1_zero / question_only / r1_zero_three_shot
learning_rate=1e-5                        # 学习率
num_rollout_steps=200                     # 训练步数，一步 = 一批 rollout + 一次参数更新
n_train_examples=6400                     # 训练集取前多少条，等于 步数×每批题数 时正好一轮
n_val_examples=1024                       # 验证集取前多少条
n_prompts_per_batch=32                    # 每步采多少道题
group_size=8                              # 每题采几条回答，32×8 = 256 条/步
gradient_accumulation_steps=128           # 梯度累积步数，需整除 32×8；单卡同跑改 256
max_tokens=512                            # 单条回答的最大 token 数，超出算截断
temperature=1.0                           # 采样温度
max_grad_norm=1.0                         # 梯度裁剪阈值
eval_every=10                             # 每多少步评估一次，0 表示不评估
eval_batch_prompts=128                    # 评估时每批多少题，只影响显存峰值
save_every=200                            # 每多少步存一次 ckpt；200 即只存末轮，0 表示不存
output_dir=outputs/grpo                   # run 目录的父目录，每个 run 一个子目录

# 双卡默认：训练与推理各占一卡
# 单卡同跑：policy_gpu 与 vllm_gpu 取同一张卡，其余按各行末尾的单卡取值改
policy_gpu=1                              # 训练卡序号；单卡时与 vllm_gpu 相同
vllm_gpu=0                                # vLLM 推理卡序号；单卡时与 policy_gpu 相同
vllm_gpu_util=0.7                         # vLLM 占整卡显存比例；单卡 0.25
vllm_kv_cache_bytes=4294967296            # KV cache 字节数（4 GiB），写死可跳过显存 profiling；单卡 2147483648
weight_sync_backend=nccl                  # 权重同步通道：分卡用 nccl，同卡必须 ipc

wandb_project=cs336-a5-grpo               # wandb 项目名
wandb_mode=online                         # offline 落本地、事后 sync；online 直接上传；disabled 关闭

# ========== 核心训练函数 ==========
# run_exp <exp_name> <lr> <seed> [额外参数...]
# 额外参数直接拼在命令末尾，argparse 取最后一个同名选项，因此能覆盖上面的公共超参
# 例：run_exp "lr_sweep" 3e-5 2026 --eval-every 20
run_exp() {
    local exp_name=$1; shift
    local lr=$1; shift
    local seed=$1; shift
    local extra_args="$@"

    echo "=== ${exp_name}  lr=${lr}  seed=${seed}  ${extra_args} ==="
    ${PYTHON} scripts/grpo_train.py \
        --experiment ${exp_name} \
        --learning-rate ${lr} \
        --seed ${seed} \
        --data-dir ${data_dir} \
        --model-id ${model_id} \
        --prompt-mode ${prompt_mode} \
        --num-rollout-steps ${num_rollout_steps} \
        --n-train-examples ${n_train_examples} \
        --n-val-examples ${n_val_examples} \
        --n-prompts-per-batch ${n_prompts_per_batch} \
        --group-size ${group_size} \
        --gradient-accumulation-steps ${gradient_accumulation_steps} \
        --max-tokens ${max_tokens} \
        --temperature ${temperature} \
        --max-grad-norm ${max_grad_norm} \
        --eval-every ${eval_every} \
        --eval-batch-prompts ${eval_batch_prompts} \
        --save-every ${save_every} \
        --output-dir ${output_dir} \
        --policy-gpu ${policy_gpu} \
        --vllm-gpu ${vllm_gpu} \
        --vllm-gpu-util ${vllm_gpu_util} \
        --vllm-kv-cache-bytes ${vllm_kv_cache_bytes} \
        --weight-sync-backend ${weight_sync_backend} \
        --wandb-project ${wandb_project} \
        --wandb-mode ${wandb_mode} \
        --launch-server \
        ${extra_args}
}

# ========== 实验命令 ==========

# (1) 50 步探针：先确认流程通、显存够、reward 在动。验证集压到 128 条，只看趋势
run_exp "probe" ${learning_rate} 0 --num-rollout-steps 50 --n-val-examples 128 \
    --eval-every 5 --save-every 0

# (2) 主实验：同一配置跑 4 个 seed，用来看曲线离散程度
run_exp "main" ${learning_rate} 2025
run_exp "main" ${learning_rate} 2026
run_exp "main" ${learning_rate} 2027
run_exp "main" ${learning_rate} 2028

# (3) lr 扫描：seed 固定 2026（1e-5 那条就是主实验，不重复跑），20 步一评省时间
run_exp "lr_sweep" 3e-6 2026 --eval-every 20
run_exp "lr_sweep" 3e-5 2026 --eval-every 20
run_exp "lr_sweep" 1e-4 2026 --eval-every 20

# (4) 提示词消融：r1_zero 是主实验的基线，这里换另外两份模板，seed 与主实验对齐
run_exp "prompt_ablation" ${learning_rate} 2025 --prompt-mode question_only --eval-every 20
run_exp "prompt_ablation" ${learning_rate} 2026 --prompt-mode question_only --eval-every 20
run_exp "prompt_ablation" ${learning_rate} 2027 --prompt-mode question_only --eval-every 20
run_exp "prompt_ablation" ${learning_rate} 2028 --prompt-mode question_only --eval-every 20
# run_exp "prompt_ablation" ${learning_rate} 2025 --prompt-mode r1_zero_three_shot --eval-every 20
# run_exp "prompt_ablation" ${learning_rate} 2026 --prompt-mode r1_zero_three_shot --eval-every 20
