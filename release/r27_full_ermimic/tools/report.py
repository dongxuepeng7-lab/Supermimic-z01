"""Rebuild only from completed, integrity-checked R27 runs. Cannot fill missing seeds."""
import time,statistics as st
from records import *
def fmt(x,k=3):
    return '—' if x is None else f'{x:.{k}f}'
def stats_text(a):
    med,mu,sd=stats(a)
    return f'{med:.4f} | {mu:.4f} ± {sd:.4f}'
def pairtable(pairs):
    if not pairs:return []
    out=['','| 工况 | Full 对照 | 指标 | Full 中位数 | Full 均值 ± SD | 对照中位数 | 对照均值 ± SD | 配对差 ± SD | 95% CI | 胜/平/负 |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for z in pairs:
        out.append('| {condition} | {reference} | {metric} | {full_median:.4f} | {full_mean:.4f} ± {full_sd:.4f} | {ref_median:.4f} | {ref_mean:.4f} ± {ref_sd:.4f} | {delta_mean:+.4f} ± {delta_sd:.4f} | [{ci95_lo:+.4f}, {ci95_hi:+.4f}] | {wins}/{ties}/{losses} |'.format(**z))
    return out
def report():
    rows,curves=collect()
    from timing import audittime
    times=audittime(rows)
    save(R/'metrics_per_seed.csv',rows,headers)
    if curves:save(R/'checkpoint_metrics.csv',curves)
    groups={m:[r for r in rows if r['method']==m] for m in methods}
    dist=[]
    if (R/'disturbance/validated.json').exists():
        from perturb_stats import tabulate
        dist=tabulate(rows)
    save(R/'disturbance_results.csv',dist,distcols)
    pairs=paired_stats(rows,dist)
    if pairs:save(R/'paired_statistics.csv',pairs)
    gate=read(R/'phase1_gate.json') if (R/'phase1_gate.json').exists() else None
    ok=all(complete(g) for g in groups.values())
    final=ok and dist and all(r['timing_clean'] for r in rows)
    stage='五对完整结果' if final else ('首种子筛查未通过，已停止批量运行' if gate and not gate['passed'] else '阶段记录，尚不可替换论文主结果')
    lines=['# ER-Mimic R27  ·  '+stage,'',time.strftime('更新于 %Y-%m-%d %H:%M:%S %Z'),'',
       '已完成训练及终点评分的种子数为 '+ '，'.join(f'{names[m]} {len(groups[m])}/5' for m in methods)+'。']
    if not complete(groups['SuperMimic']):
        lines+=['对齐版源码与转换动作均已核验。SuperMimic 的 RTX 3090 五种子重训及评分尚未全部完成。未将历史耗时、旧版策略或本地 B 代入主对照。']
    if not dist:lines+=['扰动评估尚未完成。CSV 仅保留表头，不把未测值记为零。']
    if complete(groups['B']) and complete(groups['Full']) and (R/'ablation_findings.md').is_file():
        lines+=['',(R/'ablation_findings.md').read_text().replace('本阶段的所有 110 个检查点均已计算校准误差。闭环完成率只取十个预定最终检查点。中间检查点的闭环分数为空。当前消融图不替换含 SuperMimic 的主系统比较图。','消融比较使用预定的十个最终策略。每个策略对应的世界模型均在 11 个检查点计算校准误差。')]
    lines+=['','## Phase 1 · 23001','']
    if gate:lines+=['首种子筛查'+('通过。该次结果计入五种子。' if gate['passed'] else '未通过。失败项为 '+', '.join(k for k,v in gate['checks'].items() if not v)+'。')]
    if groups['Full']:
        x=groups['Full'][0];a=R/x['attempt']; audit=read(a/'audit.json')
        lines += [f"冻结 EMA 完成 {x['completed']}/163（{x['completion_pct']:.2f}%），预设下限 139/163。历史 B 范围 143–149，仅供筛查。检查点耗时 {x['wall_min']:.2f} min，进程总耗时 {x['exit_min']:.2f} min。PyTorch 分配/保留峰值 {x['peak_allocated_MiB']:.0f}/{x['peak_reserved_MiB']:.0f} MiB，整卡采样峰值 {x['peak_device_used_MiB']} MiB。GPU 采样中额外计算进程记录为 {sum(1 for t in read(a/'process.json')['other_compute'])} 条。",
           f"世界模型异常 {audit['bad_wm_steps']} 次，策略异常 {audit['bad_actor_steps']} 次，非有限跳步 {audit['nonfinite_policy_updates']} 次，日志非有限项 {len(audit['invalid_log_entries'])}。有效权重中位数 {fmt(audit.get('median_effective'),6)}，满额阶段受限比例 {fmt(100*audit['clipped_fraction'],2) if 'clipped_fraction' in audit else '—'}%。",
           '','| 更新 | 墙钟 min | RMSE₃₂ rad | E_R(4) | E_R(8) | E_R(32) |','|---:|---:|---:|---:|---:|---:|']
        for v in read(a/'calibration.json'):
            lines.append(f"| {v['iteration']} | {v['elapsed_s']/60:.2f} | "+' | '.join(fmt(v.get(k),6) for k in list(measures)[3:])+' |')
        for k in ['rmse32_rad','E_R4']:
            v=[y.get(k) for y in read(a/'calibration.json')]
            if all(z is not None for z in v) and min(v[0],v[1])>0: lines+=['',f'{k} 的终点相对初始化变化 {(v[-1]/v[0]-1)*100:+.2f}%，相对第 500 轮变化 {(v[-1]/v[1]-1)*100:+.2f}%。']
        fin=read(a/'calibration.json')[-1]
        if fin['finite']:
            lines+=['','对照假设两条扰动分支的预测完全相同，其误差即校准集真实响应的均方根。','','| 步长 | Full | 零响应预测 | 相对误差降幅 |','|---|---:|---:|---:|']
            for h in [4,8,32]:
                u,v=fin[f'E_R{h}'],fin[f'zero_R{h}']
                lines+=[f'| {h} | {u:.5f} | {v:.5f} | {(1-u/v)*100:.3f}% |']
            lines+=['','该对照仅衡量模型是否学到扰动响应，无法分离响应监督和普通动力学训练的贡献。因监督只覆盖前 4 步，需要单独解释较长时域误差。']
        if gate and not gate['passed'] and (R/'phase1_diagnosis.md').exists():
            lines+=['',(R/'phase1_diagnosis.md').read_text()]
    else:lines+=['待核对全部 5,000 轮训练、116 块校准和 163 个动作。']
    lines+=['','### 数值容差','', '历史两次后端回放各有 65/516、67/516 个块至少一项超限。这组计数与训练 NaN/Inf 分开记录。']
    if (R/'tolerance/summary.json').exists():
        tol=read(R/'tolerance/summary.json')
        lines+=['','| 进程 | 失败/516 | fit | cal | 前向 | 响应 | GPU 重复 | CPU 重复 | CPU 重构 | 状态传输 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for z in tol['independent_runs']:lines+=['| {run} | {failed} | {fit_failures} | {cal_failures} | {forward} | {response} | {repeat} | {cpu_repeat} | {reconstruction} | {state_transfer} |'.format(**z)]
        lines+=['',f"跨进程重复性超限 {tol['cross_process_repeat_failures']}/516。分项可重叠。尺度为 0.01 rad 和 0.1 rad/s，前向阈值 0.1，响应与重复阈值分别为信号 RMS 的 10% 和 1%，下限分别为 0.1、0.01。"]
        if any(z['failed'] for z in tol['independent_runs']):
            lines+=['存在超限，不能宣称 CPU 标签与在线 Warp 动力学数值等价。未删除任何失败块，结果按跨后端监督实验解释。']
        if (R/'tolerance/diagnosis.md').exists():lines+=['',(R/'tolerance/diagnosis.md').read_text()]
    flagged=[x for x in rows if not x['original_timing_clean']]
    if flagged:
        lines+=['','### 23005 计时核查','',
                'SuperMimic 种子 23005 的原始训练用时 33.17 分钟，495 次 GPU 采样中有一次记录到 ToDesk_Session（264 MiB）。此记录不足以量化时间影响。原始计时不纳入五对耗时统计。保留原有五个策略及全部评分，按相同配置、种子和 GPU 独立复测时间。']
        if all(x['timing_clean'] for x in flagged):
            lines+=['',f"使用第一轮通过独占计算检查的复测时间 {flagged[0]['wall_min']:.2f} 分钟。该种子曲线按相同仿真步数对应复测时间和原始策略分数。显存峰值及所有性能指标来自原始运行。逐种子表保留原始耗时、复测路径和两次计时核查状态。"]
        else:
            lines+=['','复测尚未通过核验，下表 23005 的原始时间仅供核查。']
    lines+=['','## Table III 与 Fig. 4 · 主系统及消融','',
         '| 组 | 种子 | 完成 | % | min | RMSE₃₂ rad | E_R(4) | E_R(8) | E_R(32) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines+=[f"| {r['method']} | {r['seed']} | {r['completed']}/163 | "+' | '.join(fmt(r[k],6 if k=='rmse32_rad' else 3) for k in measures if k!='exit_min')+' |']
    if not rows:lines+=['','尚无完整终点。']
    if ok:
        lines+=['','### Table III · 每组五种子均值 ± 样本标准差','',
                '| 系统 | 完成数 | 完成率 (%) | 训练时间 (min) | RMSE₃₂ (rad) | E_R(4) | E_R(8) | E_R(32) |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        for m,g in groups.items():
            values=[]
            for key in ('completion_pct','wall_min','rmse32_rad','E_R4','E_R8','E_R32'):
                if key=='wall_min' and not all(x['timing_clean'] for x in rows):
                    values.append('待核验')
                    continue
                vals=[x[key] for x in g]
                prec=2 if key in ('completion_pct','wall_min') else (5 if key=='rmse32_rad' else 4)
                values.append(f'{st.mean(vals):.{prec}f} ± {st.stdev(vals):.{prec}f}')
            lines.append(f"| {names[m]} | {sum(x['completed'] for x in g)}/815 | "+' | '.join(values)+' |')
        lines+=['','图 4 的横线为平均值，灰线连接同一种子的系统。另附世界模型校准曲线，阴影表示四分位间距。评估只使用 116 个校准块。']
        if any(x['completed'] is None for x in curves):
            lines+=['闭环比较仅报告最终策略。中间检查点的完成数留空，校准误差不代表闭环完成率。']
        else:
            lines+=['闭环曲线采用各检查点的五种子完成率中位数和四分位间距。时间坐标取同一检查点各次实测时间的中位数。']
    lines+=pairtable([v for v in pairs if v['condition']=='primary'])
    for v in pairs:
        if v['condition']=='primary' and v['metric']=='wall_min':
            b=v['reference'];ratios=[(f['wall_min']/y['wall_min']-1)*100 for f,y in zip(groups['Full'],groups[b])]
            lines+=['',f"Full 相对 {b} 的墙钟变化按组均值之比为 {(v['full_mean']/v['ref_mean']-1)*100:+.1f}%，按逐对百分比的均值为 {st.mean(ratios):+.1f}%。负值表示耗时减少。"]
    lines+=['','## Fig. 5 · 扰动','', '载荷比较覆盖 163 动作 × 5 种子，同种子共享 12 个下肢连杆的 ±20% 惯量因子。躯干增加 30%（约 4.16 kg）。同时报告相对无扰动和仅惯量摄动的差值。脉冲采用原 77 条步态的支撑期事件，0 N 与 140 N × 0.10 s 配对。主分母为到达脉冲时刻的动作。完成要求跟踪原参考至末帧且脉冲后关节误差低于保持脉冲前姿态。支撑侧踝俯仰饱和占比在该步实际执行的 5 ms 子步中计算，先逐动作求比例再取平均。另列共同到达集合和所有起始动作。']
    if dist:
        lines+=['','| 方法 | 工况 | 合计完成 | 合并完成率 | 中位数 | 均值 ± SD |','|---|---|---:|---:|---:|---:|']
        for m in methods:
            for c in sorted({r['condition'] for r in dist}):
                g=[x for x in dist if x['method']==m and x['condition']==c]
                n=sum(x['completed'] for x in g);d=sum(x['denom'] for x in g)
                lines+=[f'| {m} | {c} | {n}/{d} | {100*n/d:.2f}% | '+stats_text([x['completion_pct'] for x in g])+' |']
        lines+=pairtable([v for v in pairs if v['condition']!='primary'])
    lines+=['','## Abstract 与统计口径','']
    if final:
        v=next(v for v in pairs if v['metric']=='completion_pct' and v['reference']=='SuperMimic' and v['condition']=='primary')
        lines+=["Across five paired seeds and 163 motions, ER-Mimic (Full) completed {full_mean:.2f}% of motions versus {ref_mean:.2f}% for aligned SuperMimic, a difference of {delta_mean:+.2f} percentage points (95% CI [{ci95_lo:+.2f}, {ci95_hi:+.2f}]).".format(**v)]
        lookup={(x['condition'],x['metric']):x for x in pairs if x['reference']=='SuperMimic'}
        t=lookup['primary','wall_min']
        pct=(t['full_mean']/t['ref_mean']-1)*100
        lines+=['',f"On one RTX 3090, mean time to the final checkpoint was {t['full_mean']:.2f} min for Full and {t['ref_mean']:.2f} min for aligned SuperMimic ({pct:+.1f}% relative change). Both systems used 12,865,536 online transitions per seed. Full also used 400 previously generated response blocks. Their generation time is excluded.",'','### Fig. 5 · 论文结果段','']
        for cond,phrase in [('payload30','With 30% added torso mass and randomized leg inertia'),('sham0','In the sham condition (0 N)'),('push140','Following a 140 N lateral pulse lasting 0.10 s')]:
            d=lookup[cond,'completion_pct']
            metric='completion' if cond=='payload30' else 'continuation among motions reaching the scheduled onset'
            sentence=f"{phrase}, mean {metric} was {d['full_mean']:.2f}% for Full and {d['ref_mean']:.2f}% for aligned SuperMimic (paired difference {d['delta_mean']:+.2f} pp, 95% CI [{d['ci95_lo']:+.2f}, {d['ci95_hi']:+.2f}])."
            if cond!='payload30':
                sat=lookup[cond,'ankle_pitch_sat_pct']
                sentence+=f" The support ankle pitch joint was saturated for {sat['full_mean']:.2f}% and {sat['ref_mean']:.2f}% of the observed step, respectively."
            lines+=[sentence,'']
        d=lookup['push140','delta_control_pp']
        lines+=[f"Relative to 0 N, the change in continuation was {d['full_mean']:+.2f} pp for Full and {d['ref_mean']:+.2f} pp for SuperMimic. The paired difference in these changes was {d['delta_mean']:+.2f} pp (95% CI [{d['ci95_lo']:+.2f}, {d['ci95_hi']:+.2f}]).", '','比较受扰后表现时应同时查看无扰动差异和相对变化。饱和占比描述实际达到力矩上限的时间，单凭该比例不能归因于摩擦补偿或断言控制裕度更高。']
    else:lines+=['主对照与扰动数据齐备前，不给出摘要中的相对优势或训练加速结论。']
    lines+=['','逐种子结果用样本标准差。差值统一为 Full 减对照，比例差用百分点。95% CI 采用五个种子的配对 t 区间，df = 4。完成率和扰动保留量越高越好，时间、误差和饱和比例越低越好。各指标区间未经多重比较调整。未以单个动作或校准块扩增样本量。','',
       '## 复现','',f"GPU 为 NVIDIA GeForce RTX 3090。项目提交为 `{cfg['git']}`，含启动前已有的工作区改动。训练代码快照与差异见 `config/source.json` 和 `phase0/trainer.patch`。每次从空编译缓存启动，主计时从进程启动至同步写出最终检查点，含预填、编译及保存，不含离线评估。进程退出耗时另列。",
       '', '主配置为 `'+str(BASE/cfg['base'])+'`，本次配置为 `'+str(R/'config/protocol.json')+'`。辨识表为 `'+str(BASE/cfg['inputs']['params'])+'`。左踝俯仰阻尼为 0。响应标签为 `'+str(BASE/cfg['inputs']['response_manifest_for_local_B'])+'`。固定 400 个 CPU MuJoCo fit 块预先生成，116 个 cal 块仅评估，未用锁定测试集。预算对齐限于在线仿真转移，既有标签的生成成本未计入。B 运行同批诊断，响应权重为零。Full 采用 4 步 Huber、250 轮渐增与 10% 梯度限幅。各组固定种子 23001–23005，共 12,865,536 次在线转移，5,000 次策略更新、25,000 次世界模型更新。','',
       '下列为 Full 与 B 共享配置。B 覆盖 response_weight 为 0。','','| 超参数 | 设置 |','|---|---|']
    lines.extend(f'| {k} | {v} |' for k,v in cfg['train'].items())
    if times:
        util=[x['startup_60s_total_utilization_pct'] for x in times]
        lines+=['','### 计时环境','',f"各轮使用相同 GPU，采样 {sum(x['total_samples'] for x in times)} 次，监测到额外计算进程的采样数为 {sum(x['other_compute_samples'] for x in times)}。每轮启动前检查 GPU 占用并等待空闲。桌面图形进程与远程桌面服务保持开启，监控的额外计算进程不计远程桌面。各轮最初 60 秒的全卡平均利用率范围为 {min(util):.1f}%–{max(util):.1f}%，其中包含训练进程启动本身的开销。不能排除桌面负载与设备温度等时变因素。无基于回报或耗时的选种子操作。详见 timing_audit.csv。"]
    if (R/'5080/配置包核查.md').exists():
        lines+=['','### 对照来源','','[5080 配置与原始转换清单核查](5080/配置包核查.md) 记录了两个系统在更新批量、模型结构和环境上的差异。']
    if (R/'5080/交接核验.md').exists():
        lines+=['','[已补齐的对齐版源码及输入核验](5080/交接核验.md) 记录了运行版本、原生校准接口与转换件的选择。']
        if (R/'phase0/策略精度复核.md').exists():
            lines+=['','策略导出复核、主闭环评分及三组扰动评估均允许 TF32 矩阵乘法。世界模型校准维持原精度配置。见[策略精度复核](phase0/策略精度复核.md)。']
        al=read(R/'config/aligned.json')
        lines+=['',f"对齐版 SuperMimic 的上游提交为 `{al['port_git']}`。接口与上游源码包 SHA-256 为 `{al['source']}`。逐文件清单见 [config/aligned.json](config/aligned.json)。"]
        if groups['SuperMimic']:
            path=R/groups['SuperMimic'][0]['attempt']/'official_config.json'
            runner=read(path)['runner']
            lines+=['',f"首个种子的配置为 `{path}`。其余种子的路径见 metrics_per_seed.csv 的 attempt 列，各自的 trial.json 和 official_config.json 存储实际参数。对照采用 GenCoord、原始动作输入、下一帧前馈、1024 个环境、64 步预填，模型与策略的具体参数如下。",'','| 模块 | 学习率 | 批量 | 每轮批次数 | 展开步数 |','|---|---:|---:|---:|---:|']
            for k in ['wm','policy']:
                lines.append(('| '+k+' | {lr} | {batch_size} | {num_batches} | {horizon} |').format(**runner[k]))
    tmp=R/'summary_r27.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'summary_r27.md')
    if curves and (R/'tools/plots.py').exists():
        from plots import draw
        draw(rows,curves,dist)
if __name__=='__main__':report()
