# Cross-Phase Interface and Shared Contract

跨阶段接口规范、共同约束与冻结基准文件

本目录是阶段一（[quality-and-format](../quality-and-format/README.md)）与阶段二（[hw-architecture](../hw-architecture/README.md)）之间的唯一冻结交接接口，集中存放共同格式规范、比特精确参考编解码器、冻结负载包及通用 GPU 参照基线。

## 目录文件清单

| 文件 | 用途说明 |
| :--- | :--- |
| `README.md` | 跨阶段共同约束、页格式、生命周期、离线重排与评估口径规范（本文件） |
| `kv_workload_bundle.json` | 冻结基准负载包：含 5 模型规格（`Qwen2.5-7B`、`Llama-3.1-8B`、`Mistral-7B-v0.3`、`Qwen3-8B`、`Qwen2.5-14B`）、`@3.000 bpe` 冻结逐头配置表（`NLGN_Unverified` / `Shared_PA`）与离线头重排 `π_l`、各模型 16 本冻结 16K Dev_Val PG-19 token IDs 及 book-0 KLD 对齐基准 |
| `head_lut_profiles.json` | 轻量元数据与端口画像（不含 token 序列）：汇总 5 模型逐层 `(2,2)/(2,4)/(4,2)/(4,4)` 头对直方图、`BF16_32b SoA` 精确页字节数，以及 6 模型解析读端口失衡与盈亏平衡参考模型，供阶段二解析预估与 RTL 查找表生成直接读取 |
| `kv_page_codec.py` | 独立无历史依赖的 `BF16_32b SoA` 比特精确参考实现（同时提供零依赖 Python 标准库 `*_py` 接口与 PyTorch 张量接口），包含打包/解包、双平面 SoA 7-int 描述符构造、离线头重排 `π_l` 与自检校验脚本 |
| `gpu_baseline_reference.json` | 阶段一冻结通用 GPU 参照基线：汇总 RTX 4090（21 格）与 A800-SXM4-80GB（27 格 + 14B 容量边界）的端到端延迟、封页步增量、清 L2/热 L2 注意力带宽、显存驻留及写入/封页微基准数据 |

快速校验接口包完整性与编解码比特精确还原（零 GPU、零第三方依赖）：

```bash
python3 kv_page_codec.py --verify-bundle kv_workload_bundle.json
```

---

## 一、量化与 `BF16_32b SoA` 页格式规范

- **固定几何参数**：页长固定 `L_page = 128`，头维度 `head_dim = 128`。
- **合法配置空间**：严格限定两态 `{2g128, 4g128}`；查找表中状态编码 `0` 表示 `2g128`（2-bit），`3` 表示 `4g128`（4-bit）。
- **正交非对称均匀量化**：
  - **Key（`axis = 0 / channel`）**：按通道量化，128 个通道各沿页内 128 个 token 归约求 `min / max`。
  - **Value（`axis = 1 / token`）**：按 token 量化，128 个 token 各沿 128 个通道归约求 `min / max`。
  - **尺度与码字舍入语义**：输入先对齐至原生 BF16 语义并在 FP32 下计算：
    - `lo = min(group)`，转存为 `bfloat16`；
    - `scale = max((max(group) - lo) / ((1 << b) - 1), 1e-8)`，转存为 `bfloat16`；
    - `code = clamp(round_to_nearest_even((x - float(lo)) / float(scale)), 0, (1 << b) - 1)`；
    - 还原值 `x_hat = bfloat16(float(code) * float(scale) + float(lo))`。
- **字节布局与元数据**：
  - **码字流（小端、token-major）**：K 与 V 均按 `[128 tokens, 128 channels]` 顺序将相邻通道打包进 `uint8`（低位在前）：
    - `2-bit`：每字节 4 通道（`c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)`），单头单页固定 **4,096 B**；
    - `4-bit`：每字节 2 通道（`c0 | (c1 << 4)`），单头单页固定 **8,192 B**。
  - **元数据（`BF16_32b`，小端）**：128 组 × `(scale_bf16, min_bf16)`，每组 4 字节，单头单页固定 **512 B**。
  - **双平面 SoA 与 7-int 描述符**：每层将所有 2-bit 头平面与所有 4-bit 头平面分别连续排布为两个平面（`stride_w = n_w_slots * 2048 * w`），元数据独立存放为 `[page_rows, 2, H, 128, 2]`（BF16）；每个物理头对应 7 整数描述符 `(physical_head, k_bits, v_bits, k_offset, k_stride, v_offset, v_stride)`。

---

## 二、页生命周期与 `W = 1` 缓冲契约

- **保护区与活跃页**：`Page 0`（sink 页）与最新 1 页（`W = 1` 活跃页）固定保持原生 BF16 存储并直接参与注意力计算（单头单页 32,768 B）。
- **确定性一次性封页**：活跃页随解码逐步追加 token，凑满 128 token 时执行一次确定性 2/4-bit 封页量化与打包，随后切入新一页 BF16 活跃缓冲。
- **封页后只读**：已封页永久只读，不引入未满页原地重编码、在线动态升档或读时 0-bit 稀疏跳页。

---

## 三、静态逐头配置与离线物理头重排 `π_l`

- **静态查表**：各层每个 KV 头的 `(k_bits, v_bits)` 在部署前离线静态确定，主方案为 `@3.000 bpe` 非对称分配（`NLGN_Unverified`），同字节对称绑定对照为 `Shared_PA`。
- **离线重排 `π_l`**：每层按 `(k_bits, v_bits, logical_head)` 升序生成 `physical_to_logical` 置换 `π_l`，使 `(2,2)、(2,4)、(4,2)、(4,4)` 四类位宽桶在物理头索引上连续排布。部署前离线同步重排 `q_proj / k_proj / v_proj` 输出行与 `o_proj` 输入列（见 `kv_page_codec.apply_offline_head_permutation`），**硬件侧零运行时逆 gather**。

---

## 四、对齐标准与全口径评估约定

- **比特精确对齐基准**：阶段二黄金模型与 RTL 仿真均以原生 BF16 语义和 `kv_page_codec.py` 的 `uint8` 打包/解包结果（还原最大绝对误差 `0.0`）为唯一对齐标准，并以 `kv_workload_bundle.json` 中 5 模型冻结配置与 book-0 KLD 作为端到端核验参照。
- **全口径硬件成本核算**：硬件能效与面积评估须完整覆盖片外数据与元数据访存、片上 SRAM、写侧统计/转置/封页打包、读侧反量化与计算（含固定精度与接口的 Softmax）及控制调度，并以 `gpu_baseline_reference.json` 作为通用 GPU 参照基线。

## 相关阶段

- [项目总规划](../README.md)
- [Phase 1: Quality Characterization and Storage Formats](../quality-and-format/README.md)
- [Phase 2: Dedicated Read/Write Hardware Architecture](../hw-architecture/README.md)
