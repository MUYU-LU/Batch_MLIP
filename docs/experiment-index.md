# 实验索引

以下编号按研究问题固定。run 编号按本次归位的确定顺序分配，不改写历史时间顺序。旧名称和实际文件入口见每个 run.md。

后续参数变化、重复测量或失败重试在同一 EXP 下分配新 run；禁止覆盖已有结果。

早期工作副本中尚未逐批辨认的运行记录，继续保存在 archive/legacy 的原目录结构，见文末边界说明。

## EXP-001：构建结构池与工作负载

- [run-001](../../runs/exp-001-workload-construction/run-001/run.md)：`workload-construction-v1`

## EXP-002：标定硬件时间与显存容量

- [run-001](../../runs/exp-002-hardware-capacity/run-001/run.md)：`omc_csp_scheduler_epoch3/capacity_nonfit_p2048_analysis_v1`
- [run-002](../../runs/exp-002-hardware-capacity/run-002/run.md)：`omc_csp_scheduler_epoch3/capacity_nonfit_p2048_analysis_v1_physical`
- [run-003](../../runs/exp-002-hardware-capacity/run-003/run.md)：`omc_csp_scheduler_epoch3/capacity_nonfit_p2048_analysis_v2`
- [run-004](../../runs/exp-002-hardware-capacity/run-004/run.md)：`omc_csp_scheduler_epoch3/capacity_nonfit_p2048_v1`
- [run-005](../../runs/exp-002-hardware-capacity/run-005/run.md)：`omc_csp_scheduler_epoch3/capacity_nonfit_p2048_v2`
- [run-006](../../runs/exp-002-hardware-capacity/run-006/run.md)：`hardware/raw`
- [run-007](../../runs/exp-002-hardware-capacity/run-007/run.md)：`hardware/raw_single_batch`
- [run-008](../../runs/exp-002-hardware-capacity/run-008/run.md)：`hardware/raw_expandable`
- [run-009](../../runs/exp-002-hardware-capacity/run-009/run.md)：`hardware/capacity_validation`
- [run-010](../../runs/exp-002-hardware-capacity/run-010/run.md)：`hardware/expanded/raw`
- [run-011](../../runs/exp-002-hardware-capacity/run-011/run.md)：`hardware/expanded/final`

## EXP-003：验证自动调度策略

- [run-001](../../runs/exp-003-scheduler-validation/run-001/run.md)：`omc_csp_scheduler_epoch1/clean_baseline_v1`
- [run-002](../../runs/exp-003-scheduler-validation/run-002/run.md)：`omc_csp_scheduler_epoch1/development`
- [run-003](../../runs/exp-003-scheduler-validation/run-003/run.md)：`omc_csp_scheduler_epoch1/existing_mps_smoke`
- [run-004](../../runs/exp-003-scheduler-validation/run-004/run.md)：`omc_csp_scheduler_epoch1/lifecycle_smoke`
- [run-005](../../runs/exp-003-scheduler-validation/run-005/run.md)：`omc_csp_scheduler_epoch1/recovery_implementation_pilot`
- [run-006](../../runs/exp-003-scheduler-validation/run-006/run.md)：`omc_csp_scheduler_epoch1/smoke`
- [run-007](../../runs/exp-003-scheduler-validation/run-007/run.md)：`omc_csp_scheduler_epoch1/test_refined_v1`
- [run-008](../../runs/exp-003-scheduler-validation/run-008/run.md)：`omc_csp_scheduler_epoch1/validation_refined_v1`
- [run-009](../../runs/exp-003-scheduler-validation/run-009/run.md)：`omc_csp_scheduler_epoch2/source_backed_p2048_v1`
- [run-010](../../runs/exp-003-scheduler-validation/run-010/run.md)：`omc_csp_scheduler_epoch2/source_backed_validation_p2048_v1`
- [run-011](../../runs/exp-003-scheduler-validation/run-011/run.md)：`omc_csp_scheduler_epoch3/freeze_validation_v1`
- [run-012](../../runs/exp-003-scheduler-validation/run-012/run.md)：`omc_csp_scheduler_epoch3/smoke`
- [run-013](../../runs/exp-003-scheduler-validation/run-013/run.md)：`omc-csp-workflow-validation-v1/results/logs`
- [run-014](../../runs/exp-003-scheduler-validation/run-014/run.md)：`omc-csp-workflow-validation-v1/results/mps-mix-runtime`

## EXP-004：比较外层任务分配策略

- [run-001](../../runs/exp-004-outer-scheduling/run-001/run.md)：`omc_csp_scheduler_v2_outer_policy/paired_sequence`
- [run-002](../../runs/exp-004-outer-scheduling/run-002/run.md)：`omc_csp_scheduler_v2_outer_policy/smoke`
- [run-003](../../runs/exp-004-outer-scheduling/run-003/run.md)：`omc_csp_scheduler_v2_outer_policy/validation_p512`
- [run-004](../../runs/exp-004-outer-scheduling/run-004/run.md)：`omc-csp-outer-inner-opportunity-v1/results/logs`

## EXP-005：比较 AtomBit 批量执行与 MPS

- [run-001](../../runs/exp-005-mps-comparison/run-001/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/automatic`
- [run-002](../../runs/exp-005-mps-comparison/run-002/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/automatic_neighbor_control_v2`
- [run-003](../../runs/exp-005-mps-comparison/run-003/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/automatic_outer_bucket_v1`
- [run-004](../../runs/exp-005-mps-comparison/run-004/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/automatic_outer_t5`
- [run-005](../../runs/exp-005-mps-comparison/run-005/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/automatic_outer_tail_v1`
- [run-006](../../runs/exp-005-mps-comparison/run-006/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/automatic_profiled`
- [run-007](../../runs/exp-005-mps-comparison/run-007/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/mps`
- [run-008](../../runs/exp-005-mps-comparison/run-008/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/mps16`
- [run-009](../../runs/exp-005-mps-comparison/run-009/run.md)：`t2_unique6000_auto_bfgs_vs_mps8/mps_failed_ordinal_preflight`
- [run-010](../../runs/exp-005-mps-comparison/run-010/run.md)：`t2-p6000-strict-bfgs-vs-mps16-v1/results/automatic`
- [run-011](../../runs/exp-005-mps-comparison/run-011/run.md)：`t2-p6000-strict-bfgs-vs-mps16-v1/results/mps16`

## EXP-006：比较邻居构建后端

- [run-001](../../runs/exp-006-neighbor-backends/run-001/run.md)：`omc-csp-neighbor-policy-v2/results/baseline`
- [run-002](../../runs/exp-006-neighbor-backends/run-002/run.md)：`omc-csp-neighbor-policy-v2/results/fit`
- [run-003](../../runs/exp-006-neighbor-backends/run-003/run.md)：`omc-csp-neighbor-policy-v2/results/heldout`
- [run-004](../../runs/exp-006-neighbor-backends/run-004/run.md)：`omc-csp-neighbor-policy-v2/results/integrated-policy-v2`
- [run-005](../../runs/exp-006-neighbor-backends/run-005/run.md)：`omc-csp-neighbor-policy-v2/results/integrated-unique-policy-v2`
- [run-006](../../runs/exp-006-neighbor-backends/run-006/run.md)：`omc-csp-neighbor-policy-v2/results/policy-v2-heldout`
- [run-007](../../runs/exp-006-neighbor-backends/run-007/run.md)：`omc-csp-neighbor-policy-v2/results/tensor-selector`

## EXP-007：比较任务补充策略

- [run-001](../../runs/exp-007-refill-policy/run-001/run.md)：`omc-csp-compatible-refill-v1/results/raw`
- [run-002](../../runs/exp-007-refill-policy/run-002/run.md)：`omc-csp-multigpu-local-refill-v1/results/logs`
- [run-003](../../runs/exp-007-refill-policy/run-003/run.md)：`omc-csp-multigpu-streaming-refill-v1/results/logs`

## EXP-008：验收公共批量优化接口

- [run-001](../../runs/exp-008-api-acceptance/run-001/run.md)：`atombit/p2048-g6-b256-result`
- [run-002](../../runs/exp-008-api-acceptance/run-002/run.md)：`atombit/p2048-g6-result`
- [run-003](../../runs/exp-008-api-acceptance/run-003/run.md)：`atombit/p64-result`
- [run-004](../../runs/exp-008-api-acceptance/run-004/run.md)：`atombit/rofc-p2048-g6-v2-result`
- [run-005](../../runs/exp-008-api-acceptance/run-005/run.md)：`atombit/rofc-p64-g1-v2-result`
- [run-006](../../runs/exp-008-api-acceptance/run-006/run.md)：`mace/diagnostic-v1-result`
- [run-007](../../runs/exp-008-api-acceptance/run-007/run.md)：`mace/diagnostic-v2-result`
- [run-008](../../runs/exp-008-api-acceptance/run-008/run.md)：`mace/result`

## EXP-009：评估 MACE 批量执行性能

- [run-001](../../runs/exp-009-mace-performance/run-001/run.md)：`b1-diagnostic-00047`
- [run-002](../../runs/exp-009-mace-performance/run-002/run.md)：`b1-diagnostic-00150`
- [run-003](../../runs/exp-009-mace-performance/run-003/run.md)：`b1-diagnostic-00275`
- [run-004](../../runs/exp-009-mace-performance/run-004/run.md)：`b1-diagnostic-00521`
- [run-005](../../runs/exp-009-mace-performance/run-005/run.md)：`cached-auto-policy-gate-p64`
- [run-006](../../runs/exp-009-mace-performance/run-006/run.md)：`cached-expandable-policy-gate-p64`
- [run-007](../../runs/exp-009-mace-performance/run-007/run.md)：`capacity-p256`
- [run-008](../../runs/exp-009-mace-performance/run-008/run.md)：`chunk-b244-cached-expandable`
- [run-009](../../runs/exp-009-mace-performance/run-009/run.md)：`chunk-b244-cached-native`
- [run-010](../../runs/exp-009-mace-performance/run-010/run.md)：`chunk-b244-expandable`
- [run-011](../../runs/exp-009-mace-performance/run-011/run.md)：`chunk-b244-native`
- [run-012](../../runs/exp-009-mace-performance/run-012/run.md)：`chunk-b244-short-cached`
- [run-013](../../runs/exp-009-mace-performance/run-013/run.md)：`chunk-b244-short-rebuild`
- [run-014](../../runs/exp-009-mace-performance/run-014/run.md)：`chunk-b244-shortstate-cached`
- [run-015](../../runs/exp-009-mace-performance/run-015/run.md)：`chunk-b244-shortstate-rebuild`
- [run-016](../../runs/exp-009-mace-performance/run-016/run.md)：`chunk-b244-state-cached`
- [run-017](../../runs/exp-009-mace-performance/run-017/run.md)：`chunk-b244-state-rebuild`
- [run-018](../../runs/exp-009-mace-performance/run-018/run.md)：`chunk-b256-cached-expandable`
- [run-019](../../runs/exp-009-mace-performance/run-019/run.md)：`chunk-b256-cached-native`
- [run-020](../../runs/exp-009-mace-performance/run-020/run.md)：`chunk-b256-expandable`
- [run-021](../../runs/exp-009-mace-performance/run-021/run.md)：`chunk-b256-native`
- [run-022](../../runs/exp-009-mace-performance/run-022/run.md)：`cleanup-p64-cached`
- [run-023](../../runs/exp-009-mace-performance/run-023/run.md)：`cleanup-p64-rebuild`
- [run-024](../../runs/exp-009-mace-performance/run-024/run.md)：`mps16-p6000`
- [run-025](../../runs/exp-009-mace-performance/run-025/run.md)：`mps16-p64-smoke`
- [run-026](../../runs/exp-009-mace-performance/run-026/run.md)：`optimize-pool-p64-smoke`
- [run-027](../../runs/exp-009-mace-performance/run-027/run.md)：`tensor-p6000-v2-cached-expandable`
- [run-028](../../runs/exp-009-mace-performance/run-028/run.md)：`tensor-p6000`
- [run-029](../../runs/exp-009-mace-performance/run-029/run.md)：`tensor-p64-g8-smoke`
- [run-030](../../runs/exp-009-mace-performance/run-030/run.md)：`tensor-p64-policy-gate`
- [run-031](../../runs/exp-009-mace-performance/run-031/run.md)：`tensor-p64-smoke`

## EXP-010：计算 T2 结构池的 CSP 结果

- [run-001](../../runs/exp-010-t2-csp-results/run-001/run.md)：`T2_CSP_6000`
- [run-002](../../runs/exp-010-t2-csp-results/run-002/run.md)：`T2_CSP_6000_FP64`
- [run-003](../../runs/exp-010-t2-csp-results/run-003/run.md)：`T2_CSP_FP64_restart_validation_P2`
- [run-004](../../runs/exp-010-t2-csp-results/run-004/run.md)：`T2_CSP_FP64_timeout_validation_P4`
- [run-005](../../runs/exp-010-t2-csp-results/run-005/run.md)：`T2_CSP_FP64_validation_P8`
- [run-006](../../runs/exp-010-t2-csp-results/run-006/run.md)：`T2_CSP_validation_P8`
- [run-007](../../runs/exp-010-t2-csp-results/run-007/run.md)：`T2_CSP_validation_P8_pre_literal_status_20260825_110814`
- [run-008](../../runs/exp-010-t2-csp-results/run-008/run.md)：`T2_CSP_validation_resume_P8`

## EXP-011：评估结构加载与预取性能

- [run-001](../../runs/exp-011-loader-performance/run-001/run.md)：`omc_csp_scheduler_epoch3/materialization_auto_policy_v1`
- [run-002](../../runs/exp-011-loader-performance/run-002/run.md)：`omc_csp_scheduler_epoch3/materialization_boundary_loader4`
- [run-003](../../runs/exp-011-loader-performance/run-003/run.md)：`omc_csp_scheduler_epoch3/materialization_boundary_loader4_v2`
- [run-004](../../runs/exp-011-loader-performance/run-004/run.md)：`omc_csp_scheduler_epoch3/materialization_screen_rof_a_loader2`
- [run-005](../../runs/exp-011-loader-performance/run-005/run.md)：`omc_csp_scheduler_epoch3/materialization_screen_rof_a_loader4`
- [run-006](../../runs/exp-011-loader-performance/run-006/run.md)：`omc_csp_scheduler_epoch3/materialization_screen_rof_a_loader8`
- [run-007](../../runs/exp-011-loader-performance/run-007/run.md)：`omc_csp_scheduler_epoch3/materialization_smoke`
- [run-008](../../runs/exp-011-loader-performance/run-008/run.md)：`omc_csp_scheduler_v2_outer_policy/test_p512_loader`

## EXP-012：验证目录归位与交付完整性

- [run-001](../../runs/exp-012-layout-validation/run-001/run.md)：主仓库单元测试及文件、Git、归位映射复核；373 项通过、15 项跳过。
- [run-002](../../runs/exp-012-layout-validation/run-002/run.md)：迁移后的独立推理代码测试；8 项通过。
- [run-003](../../runs/exp-012-layout-validation/run-003/run.md)：Git 历史引用固定、配置及文档提交、工作区检查与远端同步核对。
- [整理报告](../../exports/exp-012-run-001-report.md)，[机器可读审计](../../exports/exp-012-run-001-layout-audit.json)。
- [Git 收尾报告](../../exports/exp-012-run-003-git-report.md)。

共收纳 106 个已确认历史运行批次，另有 3 个整理及 Git 验证记录；历史批次内部仍保留原测量点与分片编号。

## 历史边界与待核对项

- archive/legacy/atombit_batch_lab/runs/ 与 Batch_MLIP_process_stage/runs/ 保存早期测量原目录；缺少一致的研究问题与调用批次映射，本轮不猜测编号。
- archive/legacy 下的旧源码副本、未提交改动、独立依赖和 .codex-sync 全部保留；未并入 repo。
- 历史配置与原始日志中的绝对路径作为运行证据保留。重跑时依据 archive/checkpoints/2026-10-08/organization/remote-relocations.csv 转换输入/输出路径，并生成新 run。
- repo/experiments/ 是版本控制的实验规格与验收摘要；实际运行输出使用本目录索引的 runs/。
- 本轮整理只验证文件、Git 与导入/接口可用性，不重复运行历史 GPU 性能矩阵。
