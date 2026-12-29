# FlagOmni

[English](README.md) | 中文

## 简介

FlagOmni 是 [FlagOS](https://flagos.io/) 的一部分，FlagOS 是面向多种 AI 芯片的开源系统软件栈，通过软件连接模型、系统和芯片，降低跨硬件平台的模型移植和维护成本。

FlagOmni 是一个使用 [Triton](https://github.com/triton-lang/triton) 实现的全模态生成模型（视频、图像、音频）算子库。它面向主流的生成和推理框架，提供可复用的计算实现，可针对多种硬件后端进行优化以加速生成任务。

对于生成框架的开发者，FlagOmni 旨在提供与相关接口和计算语义对齐的 Triton 实现，减少重复开发和硬件适配工作。对于算子开发者，FlagOmni 提供围绕真实生成任务组织实现、测试和性能优化的协作平台。

本项目正在积极开发中：文档和组件实现会持续增加，组件和硬件兼容性尚未完全验证。

## 公共算子

通过 `from flag_omni import ops` 使用自适应 RMSNorm、AdaLN-Zero、AdaLN-Single、1D FiLM 和分块因果 Mix-FFN。
输入形状、权重布局及测试命令见[条件调制与时空前馈算子](docs/conditioning.md)。

## 已提供的 LightX2V 算子

通用算子接口位于 `flag_omni.lightx2v`，模型策略与框架接线属于 `lightx2v-plugin-FL`。
SageAttention 对外仅有 `sage_attention`，内部根据设备和数值契约分发。
原始 BF16 QKV 在 CUDA/MUSA 上走通用实现；原始 FP8-PV 全调用目前仅支持 SM90。
MP31 已有优化核通过同一入口的通用 `quantization` 元数据接收预量化输入，
不冒充已接通原始 QKV 量化链。完整输入、scale、workspace 与工具链契约见
[英文 README](README.md#available-lightx2v-operators)。不支持的组合在计算前报错，
不静默降精度，不在执行失败后更换实现重试。

### 全注意力、专家路由与超连接

通过 `flag_omni.lightx2v` 或 `get_op(name)` 调用。所有计算局限于单设备，通信组、权重映射、切块和显存预算由调用方管理。

| 入口 | 数据契约 | 后端 |
| --- | --- | --- |
| `full_attention` | BF16 THD 非因果 GQA，按 Q 和 KV 有效前缀计算。用 FP32 自然对数 LSE 和逐头 sink 对 BF16 输出加权，尾部补零 | Hopper FA3 或 MUSA MATE varlen |
| `ranked_moe_route` | FP32 路由，偏置仅影响选择。返回 [H,T,K] 的 INT32 专家编号与无偏 FP32 权重 | PyTorch，含 CPU |
| `ranked_moe` | BF16 交错 gate/up 权重、截断 SwiGLU 和 down 投影 | 通用 Triton 或 MP31 MATE |
| `ranked_moe_workspace_bytes` | 单块临时显存估计，不含输入输出、分配器开销与厂商内部空间 | 主机 |
| `mhc_pre_norm` | BF16 多流输入、FP32 投影和归一化权重、设备侧模态编号，三个输出各自独立 | 通用 Triton |
| `mhc_residual_mix` | 逐 token Sinkhorn 混合，BF16 系数、FP32 累积，即使传入 `inplace=True` 也返回独立存储 | 通用 Triton |

Hopper 需要能返回 LSE 的 `flash_attn_interface.flash_attn_func`。MUSA 需要 MATE varlen，分组专家要求支持逐行归属的 `mate.deep_gemm.m_grouped_bf16_gemm_nt_contiguous`。MUSA 路径仍待实机验证。图捕获前须预热并固定元数据和输入地址。参见[测试和基准命令](README.md#dense-attention-ranked-experts-and-hyper-connections)。

## 安装

```bash
uv pip install -e .                  # 运行时
uv pip install -e ".[test]"          # 开发和测试
```

## 设计目标

- **Triton 实现生成计算**：为生成模型推理中的前向计算开发可复用的算子，包括归一化、激活函数、位置编码和融合内核等。
- **融合与性能优化**：针对生成任务优化算子融合、内存访问和并行计算，减少中间数据传输和执行开销。
- **多硬件后端**：基于兼容的 Triton 编译和运行环境，在不同硬件后端上适配功能并调优性能。
- **上游协作**：与目标生成框架的接口、计算语义和使用需求对齐，并跟进上游变化。
- **可验证的实现**：为算子提供正确性测试和性能基准，明确适用范围和验证条件。

## 框架覆盖范围

| 框架 | 关注领域 | 状态 |
|------|----------|------|
| LightX2V | 视频/图像生成推理算子（RMS 归一化、SwiGLU 激活、VAE 融合、旋转位置编码） | 🚧 开发中 |
| FastVideo | 统一视频生成推理与后训练算子 | 🔮 规划中 |
| xDiT | 可扩展 Diffusion Transformer 推理算子 | 🔮 规划中 |

以上框架构成初始覆盖范围。各算子的支持情况将按算子、数据类型和硬件后端记录在兼容性说明中。

## 与相关项目的关系

FlagOmni 与 FlagOS 生态中的算子库、编译器和推理框架协作开发，各有明确职责：

- **[FlagGems](https://github.com/flagos-ai/FlagGems)**：提供面向 LLM 推理的通用算子实现。FlagOmni 优先与 FlagGems 协作复用基础算子，减少重复实现。
- **FlagOmni**：专注于全模态生成模型的算子和融合计算，组织其实现、测试和性能优化。
- **生成框架及上游组件**：提供接口和计算语义的用例和参考。FlagOmni 为其关键计算路径开发和验证 Triton 实现。

## 目录结构

```text
FlagOmni/
├── src/flag_omni/
│   ├── ops/                        # 跨框架公共算子
│   ├── lightx2v/                   # LightX2V 通用 Triton 算子（归一化、激活、融合…）
│   │   └── ops/                    # Portable operator implementations
│   ├── runtime/
│   │   └── backend/                # 多硬件后端：厂商 → 框架
│   │       ├── _nvidia/
│   │       │   └── lightx2v/       # NVIDIA 硬件特化
│   │       └── _mthreads/
│   │           └── lightx2v/       # MThreads 硬件特化
│   ├── testing/                    # 共享测试工具与 fixture
│   └── utils/                      # 设备检测、配置加载、类型转换
├── tests/
│   ├── ops/                        # 公共算子参考实现、接口与精度测试
│   └── lightx2v/                   # 合约测试与数值测试
├── benchmark/
│   ├── ops/                        # 公共算子性能测试
│   └── lightx2v/                   # 时延与吞吐量基准
├── conf/
│   └── operators.yaml              # 算子注册表元数据
├── docs/                           # 文档
├── tools/                          # CI 脚本、GPU 检测、代码生成
├── CONTRIBUTING.md
├── SECURITY.md
├── LICENSE
└── pyproject.toml
```

公共算子放在 `src/flag_omni/ops/`，在 `conf/operators.yaml` 中用 `from: [shared]` 标记。框架专用算子放在 `src/flag_omni/<框架>/ops/`，硬件特化放在 `runtime/backend/_<厂商>/<框架>/`。

### 新增框架

以 FastVideo 为例，新增一个生成框架只需以下步骤：

1. **通用算子**：创建 `src/flag_omni/fastvideo/` 目录，放置该框架的 Triton 算子实现
2. **硬件特化**：在每个需要特化的硬件后端下创建对应子目录
   - `src/flag_omni/runtime/backend/_nvidia/fastvideo/`
   - `src/flag_omni/runtime/backend/_mthreads/fastvideo/`
3. **测试与基准**：创建对应的测试和性能基准目录
   - `tests/fastvideo/`
   - `benchmark/fastvideo/`
4. **算子注册**：在 `conf/operators.yaml` 中添加算子条目，使用 `from: [fastvideo]` 标注来源框架

新增框架不需要修改现有框架的代码，各框架的算子实现完全隔离。

## 开发与验证

每个算子实现应包含对应的参考实现、测试用例和性能评估方法。

### 正确性测试

- 覆盖有代表性的输入形状、数据类型和边界情况。
- 对照参考实现验证结果，指定数值误差容忍度。
- 记录测试所用的软件环境和硬件后端。

### 性能测试

- 在相同硬件、输入和精度条件下比较实现。
- 描述参考实现、预热过程和计时方法。
- 根据计算特点报告执行时间、吞吐量或设备内存使用情况。

## 贡献

欢迎贡献生成算子、框架适配、性能优化、测试和文档。

- 贡献流程请参阅[贡献指南](CONTRIBUTING.md)。
- 通过 [GitHub Issues](https://github.com/flagos-ai/FlagOmni/issues) 报告问题和建议功能。
- 安全问题请按照[安全报告说明](SECURITY.md)私下报告。

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 许可。任何包含的第三方代码须保留其原始许可证和版权声明。
