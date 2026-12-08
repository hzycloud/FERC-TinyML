# FERC-TinyML paper abstract

> Historical draft. Current manuscript: `papers/manuscript_zh.md`. Its evaluation
> unit and hardware timing scope supersede the wording below: 23,490 evaluations
> reuse 4,698 distinct windows; old MCU cycles describe a shared diagnostic trace,
> not independently executed matched modes. Matched latency/energy remain unmeasured.

## 中文摘要

电池供电的物联网边缘设备需要在有限算力、存储和能量条件下持续识别传感器时序信号，但现有微型模型通常无法同时判断何时停止计算以及最终结果是否可信。为填补这一空白，本文提出 FERC-TinyML，一套可在微控制器上运行的可靠动态时序推理框架。首先，它使用共享的 INT8 多出口网络，在每个出口描述不确定程度；其次，轻量路由模块结合剩余资源和继续计算成本，决定提前输出还是继续计算；第三，独立训练的风险判断器只接受通过校准阈值的最终标签。网络训练、路由拟合、流程选择、风险校准和最终测试均按受试者严格分离。本文以人体活动识别作为代表性时序任务，在 MotionSense 的五个随机种子和 23,490 次受试者隔离测试中，与同骨干、始终运行至最后出口的匹配单出口方案相比，FERC-TinyML 将平均准确率保持在 84.28%（基线 84.47%），把平均计算量从 74,384 降至 31,874 次乘加，降低 57.15%；在 80.67% 的接受率下，接受样本错误率为 7.36%，基线整体错误率为 15.53%。与已具备提前退出和拒识能力的 B2 相比，联合方法将接受率提高 1.07 个百分点、计算量降低 4.12%，但相对错误率收益尚未稳定出现。完整策略已部署到 STM32F103C8T6，4/4 条基准向量和 100/100 个测试窗口与主机一致，100 窗口平均时延（由实测周期换算）为 16.916 ms；能耗未测。

**关键词：** TinyML；人体活动识别；微控制器；动态推理；多出口网络；风险校准；可靠推理

## English abstract

Battery-powered edge devices must recognize sensor time-series under tight compute, memory and energy budgets, yet small models rarely know when to trust a prediction or when to stop computing. We present FERC-TinyML, a microcontroller-ready reliable dynamic inference framework. A shared INT8 multi-exit network estimates uncertainty at each exit. A lightweight router combines this uncertainty, the remaining resource budget and the cost of further computation to decide whether to stop or continue, and an independently trained risk gate accepts the final label only when its calibrated risk score passes a fixed threshold. Training, routing, policy selection, risk calibration and testing use disjoint subjects. Using human activity recognition as a representative time-series workload, we evaluated five seeds and 23,490 subject-isolated MotionSense windows. FERC-TinyML retained near-baseline accuracy (84.28% vs 84.47%) and reduced mean computation from 74,384 to 31,874 MACs, a 57.15% reduction, relative to a matched single-exit pipeline using the same backbone. It accepted 80.67% of windows with a 7.36% error rate among accepted predictions, whereas the baseline error rate was 15.53%. Against B2, which already supports early exit and abstention, the joint policy increased acceptance by 1.07 percentage points and reduced computation by 4.12%, but its relative error benefit was not stable across seeds. A representative policy ran on an STM32F103C8T6: four of four golden vectors and 100 of 100 test windows matched the host, and the mean latency derived from measured DWT cycles was 16.916 ms at 72 MHz. Energy and matched single-exit firmware latency were not measured. FERC-TinyML therefore substantially reduces mean computation and enables abstention while preserving near-baseline accuracy.

## Evidence notes

- The matched single-exit comparator uses the same INT8 backbone and test protocol but retains only the final exit. Its mean accuracy is 0.844742 across seeds 42-46 and its matched cost is 74,384 MACs.
- FERC-TinyML uses the committed MotionSense five-seed result: mean accuracy 0.8428267, acceptance 0.8066837, selective risk 0.0735880 and mean total cost 31,873.78 MACs.
- The B2 ablation changes are 1.0747 acceptance percentage points and -1,370.88 MACs on average. The selective-risk change is +0.002307 with an interval that includes zero, so the abstract does not claim stable relative risk improvement.
- Hardware figures describe the representative MotionSense seed-42 complete Q15 policy. DWT cycles are measured; milliseconds are converted using the firmware-reported 72 MHz clock. Energy remains `NOT_MEASURED`.
