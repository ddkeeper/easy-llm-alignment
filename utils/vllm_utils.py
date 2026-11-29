"""vLLM 服务的封装：起服务、发请求、同步权重。

本章只用到前两件事——起一个 vLLM 服务，把一批 prompt 喂进去拿生成结果。
权重同步（init_weight_sync / sync_policy_weights）放在 3.2.2 讲：每一步更新完策略，
得把新权重推给 vLLM，采样才算 on-policy。

⚠️ 起服务那一套用了 pkill / killpg，只能在 Linux（或 WSL）上跑。
   Windows 上把 launch_server 设成 False，连一台 Linux 机器上已经跑着的服务。
"""

import atexit
import json
import logging
import os
import signal
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

# NCCL 权重同步的打包缓冲：vLLM 默认 1 GiB × 2，训练端与推理端各一份（约 2 GiB）。
# 显存紧张时压到 256 MiB：同步改成多切几块，1B 模型只慢不到 1 s，两端各省约 1.75 GiB。
# producer 与 consumer 必须用同一组值，所以两边都从这里取。
PACKED_BUFFER_BYTES = 256 * 1024 * 1024
PACKED_NUM_BUFFERS = 2


@dataclass
class VLLMCompletion:
    """一条生成结果。"""

    text: str                  # 生成的文本（设了 include_stop_str_in_output 时，末尾带着 stop 串）
    token_ids: list[int]       # 对应的 token id，长度就是这条回答的 token 数
    finish_reason: str | None  # "stop" 正常收尾；"length" 撞到 max_tokens 被截断


@dataclass
class VLLMServer:
    """一个 vLLM 服务：start() 起进程，generate_completions() 发请求。"""

    model_id: str
    host: str = "127.0.0.1"
    port: int = 8000                      # 服务监听的端口，与 vllm serve 的 --port 一致
    gpu: int = 1                          # 用哪张卡（写进 CUDA_VISIBLE_DEVICES），只在 launch_server=True 时生效
    seed: int = 0
    load_format: str = "auto"             # "auto" 加载真实权重；"dummy" 只起服务不加载，调通链路用
    logging_level: str = "ERROR"
    gpu_memory_utilization: float = 0.9   # vLLM 最多占这张卡多少比例的显存
    kv_cache_memory_bytes: int | None = None  # 写死 KV cache 大小，跳过启动时的空闲显存 profiling
    weight_sync_backend: str = "nccl"     # "nccl" 双卡；"ipc" 训练与推理同卡
    launch_server: bool = True            # True 自己拉起 vllm serve；False 连一个已经跑着的服务
    startup_timeout: int = 600            # 等模型加载完的上限，1B 模型一般一两分钟
    shutdown_timeout: int = 30

    def __post_init__(self) -> None:
        self.base_url = f"http://{self.host}:{self.port}"
        self.process = None
        self.weight_sync_group = None
        self._sync_ready = False

    def start(self) -> None:
        """起服务并等到 /health 能通。launch_server=False 时只等，不拉进程。"""
        if self.launch_server:
            kill_existing_vllm_server(self.port)
            self.process = start_server(
                model_id=self.model_id,
                host=self.host,
                port=self.port,
                gpu=self.gpu,
                seed=self.seed,
                load_format=self.load_format,
                logging_level=self.logging_level,
                gpu_memory_utilization=self.gpu_memory_utilization,
                kv_cache_memory_bytes=self.kv_cache_memory_bytes,
                weight_sync_backend=self.weight_sync_backend,
            )
            atexit.register(self.stop)
        wait_for_server(self.base_url, self.process, self.startup_timeout)

    def stop(self) -> None:
        """关掉自己拉起来的服务进程。"""
        stop_server(self.process, timeout=self.shutdown_timeout)

    def init_weight_sync(self, policy_device: str):
        """开一条权重通道，供后面把策略权重推给 vLLM。3.2.2 用。"""
        self.weight_sync_group = init_weight_sync(
            self.base_url, policy_device, self.weight_sync_backend
        )
        self._sync_ready = True
        return self.weight_sync_group

    def sync_policy_weights(self, policy: torch.nn.Module) -> None:
        """把当前策略的权重同步进 vLLM，并清掉旧的 prefix cache。3.2.2 用。"""
        if not self._sync_ready:
            raise RuntimeError("Call init_weight_sync before sync_policy_weights.")
        sync_policy_weights(
            policy, self.base_url, self.weight_sync_group, self.weight_sync_backend
        )

    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]:
        """批量生成，返回顺序和 prompts 一一对应。

        sampling_params 必须带 temperature / max_tokens / n / seed 四个键，
        可选 stop 和 include_stop_str_in_output（r1_zero 系列设 stop=["</answer>"]）。
        batch_size 只决定分几次请求发出去，不影响结果。
        """
        return generate_completions(
            vllm_base_url=self.base_url,
            model_id=self.model_id,
            prompts=prompts,
            sampling_params=sampling_params,
            batch_size=batch_size,
        )


def _http_json(method: str, url: str, payload: dict | None = None, timeout: int = 60) -> dict:
    """发一个 JSON 请求，返回解析后的 JSON。vLLM 的 HTTP 接口都走这里。"""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    if not body:
        return {}
    return json.loads(body)


def kill_existing_vllm_server(port: int) -> None:
    """起服务前先清掉占着同一个端口的旧 vLLM 进程，免得端口冲突。仅 POSIX。"""
    pattern = f"vllm serve .* --port {port}"
    try:
        result = subprocess.run(["pkill", "-TERM", "-f", pattern], check=False)
        if result.returncode == 0:
            time.sleep(2)
            subprocess.run(["pkill", "-KILL", "-f", pattern], check=False)
    except FileNotFoundError:
        pass


def start_server(
    model_id: str,
    host: str,
    port: int,
    gpu: int,
    seed: int,
    load_format: str,
    logging_level: str,
    gpu_memory_utilization: float = 0.9,
    kv_cache_memory_bytes: int | None = None,
    weight_sync_backend: str = "nccl",
) -> subprocess.Popen:
    """拼出 vllm serve 命令并拉起子进程。

    几个旗标值得知道：
        --enable-prefix-caching    同一段前缀的 KV 直接复用。prompt 模板固定时省很多算力
        --gpu-memory-utilization   把显存吃到这个比例，剩下留给别人
        --kv-cache-memory-bytes    直接指定 KV cache 大小，跳过启动时的空闲显存 profiling
        --weight-transfer-config   开一条权重通道，3.2.2 用它把新权重推进来
        --load-format              "dummy" 可以跳过加载真实权重，先验证链路通不通
    """
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["VLLM_SERVER_DEV_MODE"] = "1"
    env["VLLM_LOGGING_LEVEL"] = logging_level
    if weight_sync_backend == "ipc":
        # IPC 靠 pickle 传 CUDA 句柄，vLLM 默认拒绝反序列化，必须显式放行。
        # 只影响本机 127.0.0.1 的服务，不对外暴露。
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    command = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--seed",
        str(seed),
        "--tensor-parallel-size",
        "1",
        "--weight-transfer-config",
        json.dumps({"backend": weight_sync_backend}),
        "--load-format",
        load_format,
    ]
    if kv_cache_memory_bytes:
        # 显式指定 KV cache 会跳过 vLLM 的空闲显存 profiling，也就不会再触发
        # "Error in memory profiling" 断言；和别人共用显卡时必须给死值。
        command += ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
    logger.info("Starting vLLM server: %s", " ".join(command))
    return subprocess.Popen(command, env=env, start_new_session=True)


def wait_for_server(base_url: str, process: subprocess.Popen | None, timeout: int) -> None:
    """轮询 /health，直到服务起来；进程提前挂了就直接报错。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {process.returncode}.")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"Timed out waiting for vLLM server at {base_url}.")


def stop_server(process: subprocess.Popen | None, timeout: int = 30) -> None:
    """给整个进程组发 SIGTERM，等不到再 SIGKILL。

    vllm serve 自己会派生子进程，只杀父进程会留下占显存的僵尸，所以要按进程组杀。
    """
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def generate_completions(
    vllm_base_url: str,
    model_id: str,
    prompts: list[str],
    sampling_params: dict,
    batch_size: int | None = None,
) -> list[VLLMCompletion]:
    """把 prompts 按 batch_size 切开，逐个 POST /v1/completions，最后拼回一个列表。"""
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    prompt_batches = [prompts]
    if batch_size is not None:
        prompt_batches = [prompts[start : start + batch_size] for start in range(0, len(prompts), batch_size)]

    completions = []
    for prompt_batch in prompt_batches:
        payload = {
            "model": model_id,
            "prompt": prompt_batch,
            "temperature": sampling_params["temperature"],
            "max_tokens": sampling_params["max_tokens"],
            "n": sampling_params["n"],
            "seed": sampling_params["seed"],
            "return_token_ids": True,
        }
        if sampling_params.get("stop") is not None:
            payload["stop"] = sampling_params["stop"]
            payload["include_stop_str_in_output"] = sampling_params.get("include_stop_str_in_output", False)

        response = _http_json("POST", f"{vllm_base_url}/v1/completions", payload, timeout=3600)
        choices = sorted(response["choices"], key=lambda choice: choice["index"])
        completions.extend(
            VLLMCompletion(
                text=choice["text"],
                token_ids=choice.get("token_ids") or [],
                finish_reason=choice.get("finish_reason"),
            )
            for choice in choices
        )
    return completions


def init_weight_sync(vllm_base_url: str, policy_device: str, backend: str = "nccl"):
    """和 vLLM 服务约定一条权重通道：本机当一个 rank，vLLM 那边当其余 rank。3.2.2 用。

    backend="ipc" 时不建 NCCL 组：训练与推理在同一张卡上，直接传 CUDA 句柄零拷贝。
    """
    if backend == "ipc":
        # IPC 后端不需要通信组，init_info 传空 dataclass 即可
        _http_json("POST", f"{vllm_base_url}/init_weight_transfer_engine", {"init_info": {}}, 60)
        return None

    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine
    from vllm.utils.network_utils import get_ip, get_open_port

    inference_world_size = _http_json("GET", f"{vllm_base_url}/get_world_size", timeout=10)["world_size"]
    world_size = inference_world_size + 1
    master_address = get_ip()
    master_port = get_open_port()
    init_info = {
        "master_address": master_address,
        "master_port": master_port,
        "rank_offset": 1,
        "world_size": world_size,
    }

    torch.cuda.set_device(torch.device(policy_device))
    with ThreadPoolExecutor(max_workers=1) as executor:
        init_future = executor.submit(
            _http_json,
            "POST",
            f"{vllm_base_url}/init_weight_transfer_engine",
            {"init_info": init_info},
            60,
        )
        weight_sync_group = NCCLWeightTransferEngine.trainer_init(
            {
                "master_address": master_address,
                "master_port": master_port,
                "world_size": world_size,
            }
        )
        init_future.result()

    return weight_sync_group


def sync_policy_weights(policy: torch.nn.Module, vllm_base_url: str,
                        weight_sync_group, backend: str = "nccl") -> None:
    """把策略权重推进 vLLM，并作废由旧权重算出来的 KV cache。

    顺序不能换：先 pause 让服务停手，再传权重，最后 reset 缓存并 resume。
    否则传一半时进来的请求会读到新旧混合的权重。
    """
    weights = list(policy.named_parameters())
    torch.cuda.set_device(next(policy.parameters()).device)
    _http_json("POST", f"{vllm_base_url}/pause", timeout=60)

    if backend == "ipc":
        # 训练与推理同卡：传 CUDA IPC 句柄，不分配打包缓冲（省掉两端各约 2 GiB）。
        # NCCL 在两个进程共卡时会直接报 "Duplicate GPU detected"，只能走这条。
        from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine

        IPCWeightTransferEngine.trainer_send_weights(
            iterator=iter(weights),
            trainer_args={"mode": "http", "url": vllm_base_url},
        )
    else:
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLTrainerSendWeightsArgs,
            NCCLWeightTransferEngine,
        )

        update_info = {
            "names": [name for name, _ in weights],
            "dtype_names": [str(tensor.dtype).split(".")[-1] for _, tensor in weights],
            "shapes": [list(tensor.shape) for _, tensor in weights],
            "packed": True,
            "packed_buffer_size_bytes": PACKED_BUFFER_BYTES,
            "packed_num_buffers": PACKED_NUM_BUFFERS,
        }

        with ThreadPoolExecutor(max_workers=1) as executor:
            update_future = executor.submit(
                _http_json,
                "POST",
                f"{vllm_base_url}/update_weights",
                {"update_info": update_info},
                300,
            )
            NCCLWeightTransferEngine.trainer_send_weights(
                iterator=iter(weights),
                trainer_args=NCCLTrainerSendWeightsArgs(
                    group=weight_sync_group,
                    packed=True,
                    packed_buffer_size_bytes=PACKED_BUFFER_BYTES,
                    packed_num_buffers=PACKED_NUM_BUFFERS,
                ),
            )
            update_future.result()
    _http_json("POST", f"{vllm_base_url}/reset_prefix_cache", timeout=60)
    _http_json("POST", f"{vllm_base_url}/resume", timeout=60)
