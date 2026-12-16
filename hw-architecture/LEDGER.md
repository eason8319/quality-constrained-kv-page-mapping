# hw-architecture 实验总账本

本阶段研究大纲与止损原则以同目录 `README.md` 为准，项目总规划以 `../README.md` 为准；跨阶段共同格式、编解码比特精确基准、冻结负载包与通用 GPU 参照以 `../interface/`（`README.md`、`kv_workload_bundle.json`、`head_lut_profiles.json`、`kv_page_codec.py`、`gpu_baseline_reference.json`）为唯一冻结交接接口，阶段一实证脉络以 `../quality-and-format/LEDGER.md` 为准。阶段二硬件平台边界、比特精确黄金模型、基线对照契约与标准测试向量以 `model/platform_spec.json`、`model/golden_model.py` 及 `runs/baseline/` 为当前基准；具体读写微架构方案、探索变量（阵列配置、Softmax 吞吐、SRAM 分体及待工艺库确认项等）与单轮实验口径不预先绑定，随探索实证动态演进（各次实验生效规格、配置与自检日志以 `runs/HW-XX/` 归档为准），以公平硬件对比下的端到端系统净收益作为收敛准绳。本账本仅用于沉淀阶段二探索脉络，严格遵循“只追加、不改写”原则：禁止重写历史条目，仅在单轮实验审计定案或明确示意记账时于表尾追加一条。

# 实验账本（LEDGER — 只追加）
