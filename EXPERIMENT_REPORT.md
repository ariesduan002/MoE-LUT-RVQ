# MoE-LUT (v1 & v2) 实验分析报告

> 完整数据来源于 Google Drive `MyDrive/MoE_LUT_Experiment/outputs/all_stages_summary.csv`（共 18 组完整实测：Stage 1 `OLMoE-1B-7B` 10 组含 v1 & v2 + Stage 2 `Qwen1.5-MoE-A2.7B-Chat` 8 组原生 BF16）。

## 1. 核心实测结论（100% 冻结基座权重，SHA-256 严格 0 比特修改）

1. **MoE-LUT v2 攻克精度瓶颈（`OLMoE-1B-7B` · L4 4-bit）**：
   - **Task A**：NLL `0.8343 → 0.2160`（**-74.1%**），EM `0.00 → 0.54`（达 `LoRA-r8` `0.62` 的 **87.1%**）；
   - **Task B**：NLL `7.4472 → 1.0156`（**-86.4%**），EM `0.00 → 0.14`（**100% 追平 `Router-Only` `0.14`**，达 `LoRA-r8` `0.16` 的 **87.5%**）；
   - **系统效率**：体积 **`71.1 KB`**（比 `LoRA` 小 **115×**、比 `Router-Only` 小 **58×**）；热切换 **`79.6–83.6 μs`**（比 `LoRA` 快 **27–28.5×**）；`Batch=64, S=64` 融合延迟 **`819.7–820.5 ms`**（比 `LoRA` 快 **8.7–8.9×**）；
   - **全场最优负载均衡**：Task A `Imbalance = 5.137`、Task B `3.839`，优于 Base / Router-Only / LoRA。
2. **MoE-LUT v1 极限多租户密度（`Qwen1.5-MoE-A2.7B-Chat` · A100 原生 BF16）**：
   - 单技能仅 **`1.414 KB`**（比 `LoRA-r8` 小 **8,712×**），1,000 并发租户仅 **`1.38 MB`**（全驻 A100 L2 Cache）；
   - 热切换 **`25.8–26.2 μs`**（比 `LoRA` 快 **147×**），`Batch=64, S=64` 延迟 **`313.5 ms`**（比 `LoRA` 快 **25.1–25.6×**，比 `Router-Only` 快 **19.9×**）；
   - Task A NLL `0.7733 → 0.5910`（-23.6%），Task B NLL `5.6038 → 5.1806`（-7.6%）。

## 2. 完整 18 组实验数据

| Stage | Model | Task | Method | Prec | NLL | EM | Adapter_KB | 1k_Tenants_MB | HotSwap_us | B64_S1_ms | B64_S8_ms | B64_S64_ms | Imbalance | Hash_0Diff |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_a | base | 4bit | 0.8343 | 0.00 | 0.000 | 0.0000 | 0.000 | 791.88 | 1021.06 | 6015.51 | 6.708 | True |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_a | moe_lut | 4bit | 0.9228 | 0.00 | 1.008 | 0.9842 | 24.504 | 779.63 | 795.34 | 793.95 | 10.406 | True |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_a | **moe_lut_v2** | 4bit | **0.2160** | **0.54** | **71.137** | **69.4695** | **79.557** | **804.35** | **820.61** | **819.70** | **5.137** | **True** |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_a | router_only | 4bit | 0.1206 | 0.66 | 4101.952 | 4005.8126 | 555.738 | 793.97 | 1034.87 | 6177.47 | 6.176 | False |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_a | lora | 4bit | 0.1068 | 0.62 | 8214.729 | 8022.1958 | 2268.185 | 953.32 | 1165.93 | 7273.13 | 6.561 | False |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_b | base | 4bit | 7.4472 | 0.00 | 0.000 | 0.0000 | 0.000 | 799.37 | 1020.08 | 5997.98 | 4.014 | True |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_b | moe_lut | 4bit | 5.3050 | 0.00 | 1.008 | 0.9842 | 23.914 | 778.66 | 796.19 | 793.76 | 12.911 | True |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_b | **moe_lut_v2** | 4bit | **1.0156** | **0.14** | **71.137** | **69.4695** | **83.580** | **801.42** | **822.22** | **820.45** | **3.839** | **True** |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_b | router_only | 4bit | 0.9095 | 0.14 | 4101.952 | 4005.8126 | 555.356 | 794.07 | 1031.21 | 6232.52 | 4.230 | False |
| stage1_olmoe | OLMoE-1B-7B-0924-Instruct | task_b | lora | 4bit | 0.8860 | 0.16 | 8214.729 | 8022.1958 | 2256.008 | 952.32 | 1140.28 | 7177.53 | 4.013 | False |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_a | base | bf16 | 0.7733 | 0.00 | 0.000 | 0.0000 | 0.000 | 307.81 | 816.20 | 6225.48 | 4.698 | True |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_a | moe_lut | bf16 | 0.5910 | 0.00 | 1.414 | 1.3809 | 26.226 | 305.28 | 315.50 | 313.46 | 6.262 | True |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_a | router_only | bf16 | 0.0950 | 0.62 | 5768.319 | 5633.1244 | 840.042 | 308.33 | 832.46 | 6229.35 | 5.521 | False |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_a | lora | bf16 | 0.0704 | 0.72 | 12319.039 | 12030.3116 | 3833.769 | 363.09 | 1018.28 | 7873.68 | 4.616 | False |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_b | base | bf16 | 5.6038 | 0.00 | 0.000 | 0.0000 | 0.000 | 307.96 | 822.37 | 6306.20 | 2.958 | True |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_b | moe_lut | bf16 | 5.1806 | 0.00 | 1.414 | 1.3809 | 25.828 | 305.51 | 315.95 | 313.97 | 6.770 | True |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_b | router_only | bf16 | 0.8050 | 0.16 | 5768.319 | 5633.1244 | 857.661 | 308.57 | 816.80 | 6286.84 | 4.892 | False |
| stage2_qwen15 | Qwen1.5-MoE-A2.7B-Chat | task_b | lora | bf16 | 0.7843 | 0.14 | 12319.039 | 12030.3116 | 3834.311 | 362.17 | 1029.69 | 8051.05 | 3.246 | False |
