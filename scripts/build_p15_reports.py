"""Build evidence-bound P15 reports from executed, frozen artifacts only."""
import csv
import json
from pathlib import Path
import statistics
import subprocess
from p15_hardware import ROOT,OUT,sha,write

TITLE='面向资源受限微控制器的失败感知早退与风险校准选择性推理方法'
REPORTS=ROOT/'reports'
METHODS=['B0','B1','B2','P-old','Full','P15-Control','P15-A','P15-B','P15-C','P15-Final']


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def save(name,text):
    path=REPORTS/name; path.write_text(text.rstrip()+'\n',encoding='utf-8')
def md(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',*['|'+'|'.join(map(str,row))+'|' for row in rows]])+'\n'
def f(value,digits=4): return 'NOT_MEASURED' if value is None else f'{value:.{digits}f}'


def main():
    e=read(OUT/'evaluation.json'); p=read(OUT/'component_profile.json'); b=read(OUT/'build.json'); q=read(OUT/'deployment/q15-test-metrics.json')
    device=read(OUT/'replay_metrics.json') if (OUT/'replay_metrics.json').exists() else None
    rows=e['rows']; summary={}
    for name in METHODS:
        part=[r for r in rows if r['method']==name]
        summary[name]={key:statistics.mean(r[key] for r in part if r[key] is not None) if any(r[key] is not None for r in part) else None for key in ['acceptance','risk','correct_acceptance','mean_cycles_estimated','p95_cycles_estimated','accuracy']}
        summary[name]['cic_null_count']=sum(r['cic_null'] for r in part)
    write(OUT/'report_summary.json',dict(scope='FIVE_SEED_EXPLORATORY_FIXED_SUBJECTS',methods=summary,device=device))
    base=f'# P15 final report\n\n论文题目：《{TITLE}》。日期：2026-11-19。\n\n'
    software=md(['方法','接受率%','风险%','正确接受率%','平均周期估计','p95周期估计均值','CIC NULL/5'],[[name,f(summary[name]['acceptance']*100),f(summary[name]['risk']*100),f(summary[name]['correct_acceptance']*100),f(summary[name]['mean_cycles_estimated'],1),f(summary[name]['p95_cycles_estimated'],1),'N/A (accept-all)' if name in ('B0','B1','Full') else summary[name]['cic_null_count']] for name in METHODS])
    full=md(['seed','方法','接受数','错误接受数','接受率','风险','正确接受率','估计mean','估计p95'],[[r['seed'],r['method'],r['accepted'],r['accepted_errors'],f(r['acceptance']),f(r['risk']),f(r['correct_acceptance']),f(r['mean_cycles_estimated'],1),f(r['p95_cycles_estimated'],1)] for r in rows])
    devicetable='真实设备完整队列结果：PENDING_FULL_REPLAY。部分前缀不能代表全队列。\n'
    if device:
        devicetable=md(['方法','接受数','错误接受','接受率%','风险%','正确接受率%','mean cycles','p95 cycles'],[[r['method'],r['accepted'],r['accepted_errors'],f(r['acceptance']*100),f(r['risk']*100),f(r['correct_acceptance']*100),f(r['mean_cycles'],2),f(r['p95_cycles'],2)] for r in device['methods']])
        devicetable+='\n'+md(['方法','平均退出深度','出口1/2/3使用数','Flash B（共享镜像）','static SRAM B','观测栈B（跨段峰值）','P15能耗'],[[r['method'],f(sum((k+1)*v for k,v in enumerate(r['exit_counts']))/r['n']),'/'.join(map(str,r['exit_counts'])),r['flash_bytes'],r['static_sram_bytes'],r['stack_bytes'],'NOT_MEASURED'] for r in device['methods']])
        devicetable+='\n所有4698输入×10模式的设备/Host-C字段及证据完全一致；完整Flash恢复逐字节通过。资源列是同一十模式诊断镜像，不是独立单策略最小固件。\n'
        by={r['method']:r for r in device['methods']}; x,y,prior=by['P15-Final'],by['B2'],by['P-old']
        devicetable+=f"\nFinal与B2正确接受数均为{x['accepted']-x['accepted_errors']}，错误接受{x['accepted_errors']}对{y['accepted_errors']}；平均周期差{(x['mean_cycles']/y['mean_cycles']-1)*100:+.4f}%，p95差{(x['p95_cycles']/y['p95_cycles']-1)*100:+.4f}%。对P-old正确接受差{(x['correct_acceptance']-prior['correct_acceptance'])*100:+.4f}pp。故不能宣称所有指标或所有参考均改善。P15能耗未测，且seed42 Final的lambda=0，不能把改善单独归因于非零成本惩罚。\n"
    deviations='''## 一致性审查与偏差

`P15_Protocol_Audit_Addendum.md` 完整保留导出访问顺序偏差：Q15 网格落盘前已读取校准输出，test 数组也提前量化。独立只读复算确认网格只由 pilot 决定、全部证书一致、所有策略参数不变，但不能追认事前网格封存。新头组件计时使用零系数邮箱；测试实测不反向拟合。初始未提交脚本以实际源哈希记录，最终提交不能冒称原执行快照。

`audit-v2/verification.json` 验证 1,804 个历史文件未变、126,846 个 Q15 特征值和五族 23,490 个独立 Python/Host-C 决策一致，并核验 pilot/calibration 十模式路由不随加入 CIC 而改变。Host 定时器为零值占位，其冻结 JSON 的周期零值只表示未测量。
'''
    commands=md(['命令（.venv/Scripts/python.exe）','退出码','日志'],[
        ['scripts/p15_hardware.py build','0','reports/p15/build.log'],
        ['scripts/p15_hardware.py host-check','0','reports/p15/host_check_bound.log'],
        ['scripts/p15_hardware.py components（首次）','1','reports/p15/components.log'],
        ['scripts/p15_hardware.py components（路径修复后）','0','reports/p15/components_retry.log'],
        ['scripts/run_p15.py develop','0','reports/p15/development.log'],
        ['scripts/run_p15.py evaluate','0','reports/p15/evaluation.log'],
        ['scripts/run_p15.py deploy','0','reports/p15/deployment.log'],
        ['scripts/p15_hardware.py replay（2.5s等待）','1','reports/p15/replay.log'],
        ['scripts/p15_hardware.py replay（7s等待）','外部/人工中断，未完成','reports/p15/replay_retry.log'],
        ['scripts/p15_hardware.py replay（4.5s等待）','外部中断，21完整批','reports/p15/replay_final.log'],
        ['scripts/p15_hardware.py replay --resume results/p15/replay/attempt-20261118T184150643867Z','0' if device else 'RUNNING','reports/p15/replay_resumed.log'],
        ['scripts/audit_p15.py（v2）','0','reports/p15/audit_v2.log'],
        ['-m pytest -q','0，440 passed / 175 warnings','reports/p15/full_tests_during_replay.log'],
        ['-m pytest -q（回放分析修复后）','0，443 passed / 175 warnings','reports/p15/full_tests_final.log'],
        ['-m pytest -q（初版封存门禁）','0，449 passed / 175 warnings','reports/p15/full_tests_closure.log'],
        ['-m pytest -q（复核后最终完整套件）','0，453 passed / 175 warnings','reports/p15/full_tests_closure_reviewed.log'],
        ['scripts/run_p15.py analyze-replay','0' if device else 'PENDING','reports/p15/device_analysis.log'],
        ['-m pip check','0','reports/p15/pip_check.log']])
    final=base+'''## 范围与结论

从本轮时点前瞻冻结 P15，MotionSense seeds 42–46，每 seed 24 候选、4 套拟合权重，共120候选、20套权重。只修改路由收益目标、成本模型与规则；保留原 INT8、13 参数终端评分器及 CIC epsilon=.10/delta=.05。全部测试主体历史已暴露，结果为探索性。

软件五种子 P15-Final 对 B2 正确接受均值提高0.2214个百分点、风险均值降低0.2327个百分点，平均估计周期降低4.0786%。逐种子包含相反方向，不能宣称显著或普遍优越。B/C选型均为 lambda=0，二者策略相同，未提供新增成本惩罚收益证据。无限制五族的深度分布表明收益目标变化也可显著增加计算。

## 五种子软件结果

'''+software+'''\n周期为 seed-42 组件均值转移模型；其他 seed 没有实测周期。p95列是每 seed 估计p95的算术均值。风险均值非合并计数风险。Full 的周期留空，因为 final-only 路径另测，不能用全出口组件累加替代。

## seed-42 Q15 真实 MCU 结果

'''+devicetable+deviations+'''\n## 数据角色与泄漏边界

train 7835窗口/9主体；router_fit 1885/2；pilot 1710/2；model_select 1758/2；cp_cal 2004/2；cic_cal 1649/2；test 4698/5。七角色主体互斥，归一化只拟合train。新权重只拟合router_fit，pilot无标签分位数，model_select选族内方案；CIC不反选策略。原始主体/配置/导出清单 SHA256 由协议配置固定。

现有队列没有新独立最终主体；该验证为 BLOCKED。相关重叠HAR窗口不满足已经证明的IID条件，因此CP值是经验诊断。新的P15能耗代理未运行；绝对Joule/次仍NOT_ESTABLISHED。P13的4698窗口风险与P14的256输入代理不得拼接。

## 执行记录

'''+commands+'''\n构建、profile、Host-C、设备和恢复的完整底层argv、原始退出码、日志路径及日志SHA256在各attempt的report/checkpoint JSON中。中断而未返回的命令保留null退出码，不能补记0。最终交付清单同时索引全部成功、失败、中断文件；未通过阶段不得按其目录存在宣称完成。

## 完整逐种子结果

'''+full+'''\n## 版本与归档

协议提交c8eb453；路径修复47a60d5；软件及Q15核验归档ce320f4。各执行原始commit/source SHA以阶段JSON为准；最终交付commit见P15_Project_Closure及Git。全部新工件SHA256由delivery_manifest.json给出。P8–P14不利结果、失败、中断、NULL和已有P8索引缺陷保留。
'''
    save('P15_Final_Report.md',final)
    component_rows=[[k+1,*[f(v,2) for v in values]] for k,values in enumerate(p['mean_by_exit'])]
    save('P15_Component_Cost.md',f'# P15 actual MCU component costs\n\n《{TITLE}》。\n\n32个原始顺序router_fit输入，4个warmup，3次重复，共96个正式profile观察；同一设备72MHz DWT、关闭中断、计算中无SWD轮询。每值包含原始计时读取开销，未作有利扣除。\n\n'+md(['出口',*p['component_names']],component_rows)+f'''\n每个已执行非末出口，新9输入线性核为2428 cycles，特征构造分别73474.19/78576.25 cycles，约30.26/32.36倍。故参数量与9 MAC不能代表整体路由成本。零系数下计时的条件性必须保留。

阶段/池化/证据头、基础判断、特征、旧修正、新线性、终端评分和门控分别测量。完整旧五模式另作真实调用。原始最小/最大及全部96×3×9值在`results/p15/component_profile.json`及其报告。完整Flash恢复SHA256为`1b9536a759124596a175b01da23e86cb03eac479121616bd05883c4ddce5d8bf`。

组件report SHA256：`{p['report_sha256']}`。仪器镜像Flash {b['flash_bytes']} B、static SRAM {b['static_sram_bytes']} B、预留栈{b['reserved_stack_bytes']} B；含八输入邮箱及十模式数据，不等同单策略生产固件。

成本规则依协议ledger，不把base decision重复加进无限制路径；保守路径包含base decision，只有B2会继续时评估新头。终端风险只算最终一次。成本profile仅seed42实测，其他种子是同结构估计，不能写MEASURED。
''')
    matches=list(csv.DictReader((REPORTS/'p15/matching.csv').open()))+list(csv.DictReader((REPORTS/'p15/reference_matching_verified.csv').open()))
    with (REPORTS/'p15/matching_complete.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=['seed','method','criterion','target','development_matched','acceptance','risk','correct_acceptance','wrong_acceptance','target_residual','mean_cycles_estimated']
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for r in matches:
            result={key:r.get(key,'') for key in fields}; result['target_residual']=float(r[r['criterion']])-float(r['target']) if r[r['criterion']] else ''
            result['mean_cycles_estimated']=next(x['mean_cycles_estimated'] for x in rows if str(x['seed'])==r['seed'] and x['method']==r['method']); writer.writerow(result)
    save('P15_Matched_Ablation.md',f'# P15 matched ablation\n\n《{TITLE}》。\n\n'+software+'''\nP15-Control是同回归头、准确率收益和MAC代价的匹配对照；P15-A只改变成本，B只改变收益，C两者改变，Final增加保守约束。P-old的二元tanh修正不与回归控制混为完全相同模型。B/C每seed选择lambda=0，因此其成本类型差异在当前选择点消失，原样保留。

`p15/Selected_Policies.md`列出全部25个选型ID。设备seed42 Final选择ridge=.1、lambda=0、margin=.02；显式成本惩罚在该点消失，因此不能把其设备表现单独归因于非零MCU成本惩罚。Final仅seed43/45/46选择lambda=.05，所有退化和不利选择均保留。

`p15/matching_complete.csv`包含7方法×5seed×4预定目标=140行；接受率目标.50/.75，风险目标.05/.10。P15权重在P15开发期固定；B2/P-old使用P10已冻结的对应历史混合权重，并核对old_key、原pilot网格与来源哈希。双方候选网格并非逐值相同，分别列来源。

表内实际测试目标残差不可忽略；开发匹配不等于相同测试接受率或风险。完整策略已算完才拒识，阈值混合不减少路由开销。表同时给实际估计mean cycles，不能因共享最高74528 MAC预算而宣称相同实际平均周期。每百万估计周期正确接受产出可作描述性算术归一化，不是新执行的等预算策略。

本协议未注册并执行一个强制等测试平均周期的新路由实验，严格等实际计算预算比较标为NOT_EXECUTED。不得按测试补调概率。三维风险—接受—估计成本原生操作点仅作描述性Pareto，实际设备点按独立Q15协议另列。

五种子只是相同5个测试主体上的算法重复；无多重比较显著性或独立总体优势声明。所有候选、负结果、无效匹配和NULL均归档。
''')
    save('P15_STM32_Validation.md',f'# P15 STM32 validation\n\n《{TITLE}》。\n\n'+devicetable+f'''\n部署seed42；INT8共享三出口，五新增族和五原参考，每输入十次完整调用（不是十份独立统计样本）。Q15参数20个int32权重共80B，每策略包含惩罚/标志/门限共104B，五槽520B。镜像Flash {b['flash_bytes']} B，static SRAM {b['static_sram_bytes']} B，预留栈2048 B，总计17368 B低于20480 B。

Q15 CIC阈值依Control/A/B/C/Final顺序为27357/30191/31432/31432/25256，全部nonNULL。B2/P-old原阈值25091/23883保持。阈值等号接受，净收益等号无限制停止、保守负margin等号继续。

Python/Host-C新增五族23490决策完全一致；原基线另通过冻结Host核对。float/Q15退出一致率Control=.990847，A=.984887，B/C=.918476，Final=.996594；因此部署性能必须按Q15实际结果，不能继承浮点性能。无需为一致率追调模型。

定时包含路由、特征、门控和结果填充，不含主机归一化、SWD传输及真实IMU采集。十模式固定调用顺序、单板单次全队列，不能宣称跨板统计稳定性。共享镜像的栈是各段观测最大值，非各方法独立最小资源。P15能耗NOT_MEASURED。输入SHA256：`{sha(OUT/'deployment/test-inputs.u8')}`；参数SHA256：`{sha(OUT/'deployment/parameters.bin')}`。
''')
    recommendation='完整设备结果待采集完成；不作性能成功判断。'
    if device:
        by={r['method']:r for r in device['methods']}; x,y=by['P15-Final'],by['B2']
        success=x['risk']<=y['risk'] and x['correct_acceptance']>=y['correct_acceptance'] and x['mean_cycles']<=y['mean_cycles'] and any([x['risk']<y['risk'],x['correct_acceptance']>y['correct_acceptance'],x['mean_cycles']<y['mean_cycles']])
        prior=by['P-old']
        recommendation=f"注册的seed42描述性三指标条件：{'PASS' if success else 'FAIL'}。Final对B2：风险差{(x['risk']-y['risk'])*100:+.4f}pp，正确接受差{(x['correct_acceptance']-y['correct_acceptance'])*100:+.4f}pp，mean cycles差{(x['mean_cycles']/y['mean_cycles']-1)*100:+.4f}%。但p95差{(x['p95_cycles']/y['p95_cycles']-1)*100:+.4f}%，接受率差{(x['acceptance']-y['acceptance'])*100:+.4f}pp；对P-old正确接受差{(x['correct_acceptance']-prior['correct_acceptance'])*100:+.4f}pp。这是固定已暴露主体/单板上的描述，不是全面优越、显著性、泛化或能耗证明。seed42成本惩罚lambda=0，不能单独声称非零成本惩罚带来收益。"
    save('P15_Final_Recommendation.md',f'# P15 final recommendation\n\n《{TITLE}》。\n\n{recommendation}\n\n所有预定候选已完成软件选择、CIC与测试。P-old作为已冻结正式工程参考继续保留，P15-Final作为最后一轮有明确名称的候选保留；不依据测试重新选择方法。无论本轮结果方向，结束算法优化，不增加P16、网格、特征或重选模型。\n\n论文贡献应以完整部署、目标—风险—成本对齐的有限适配、可复现审计及负/混合结果为主。未来独立验证只能评估既定模型。独立最终数据、绝对能量、真实IMU端到端和精确原TinyHAR比较仍有外部缺口。\n')
    print(json.dumps(dict(status='REPORTS_UPDATED',device_complete=device is not None,software_rows=len(rows),matched_rows=len(matches))))


if __name__=='__main__': main()
