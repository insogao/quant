"""Reports only 2024 validation results; never opens test outcomes."""
import json
from datetime import datetime
from .common import CODE,write_json,sha256

def main():
    from .grid_E import ROOT,jobs
    ledger=[json.loads(s) for s in (CODE.parent/'research_log/attempts.jsonl').read_text(encoding='utf8').splitlines()]
    def wall_seconds(job,fallback):
        events=[r for r in ledger if r.get('scope')=='grid_E' and r.get('job')==job]
        starts=[r for r in events if r['status']=='started']; ends=[r for r in events if r['status']=='completed']
        return (datetime.fromisoformat(ends[-1]['timestamp'])-datetime.fromisoformat(starts[0]['timestamp'])).total_seconds() if starts and ends else fallback
    rows=[]
    for spec in jobs():
        if spec['kind']!='fine': continue
        obj=json.loads((ROOT/spec['job']/'done.json').read_text()); r=obj['result']; b=r['best']; ex=b['ex_open_limit']
        rows.append(dict(job=spec['job'],ic=b['ic'],ex_ic=ex['ic'],hac6_t=b['hac6_t'],ex_hac6_t=ex['hac6_t'],delta_L3=b['ic']-.10560,best_epoch=b['epoch']+1,pretrain_loss=r['pretrain_validation_loss'],seconds=wall_seconds(spec['job']+'_'+spec['mode'],r['seconds'])))
    bench=json.loads((ROOT/'benchmark_10M/done.json').read_text())['result']
    loading=json.loads((ROOT/'loading_benchmark.json').read_text())
    loader_version=__import__('hashlib').sha256((sha256(CODE/'loading.py')+sha256(CODE/'fast_inference.py')).encode()).hexdigest()[:12]
    hot=json.loads((ROOT/f'loading_hot_{loader_version}.json').read_text())
    lines=['# 阶段 E：1M 验证网格','', '仅使用2025折训练与2024验证数据；未读取测试结果。L3Rank同折H5验证IC=0.10560；没有提供L3可成交口径验证IC，因此不计算该口径相对L3的差。','',
      '| 运行 | IC | ex_open_limit IC | HAC6 t | ex HAC6 t | ΔL3 | 最佳轮 | 预训练验证损失 | 微调墙钟秒 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows: lines.append(f'| {r["job"]} | {r["ic"]:.6f} | {r["ex_ic"]:.6f} | {r["hac6_t"]:.3f} | {r["ex_hac6_t"]:.3f} | {r["delta_L3"]:.6f} | {r["best_epoch"]} | {r["pretrain_loss"] if r["pretrain_loss"] is not None else "N/A"} | {r["seconds"]:.1f} |')
    lines+=['','微调墙钟以同一逻辑试验首次started至completed计，包含暂停恢复的间隔；不因恢复重计试验或epoch。预训练与缓存耗时另列，复用项不重复累计。','', '| 任务 | 秒 | 说明 |','|---|---:|---|']
    for spec in jobs():
        out=ROOT/spec['job']
        if spec['kind']=='pretrain':
            obj=json.loads((out/'pretrain.json').read_text()); assert len(obj['pre_validation'])==3
            lines.append(f'| {spec["job"]} | {wall_seconds(spec["job"]+"_pretrain",obj["seconds"]):.1f} | 完整3轮预训练，含验证 |')
        if (out/'cache.json').exists():
            obj=json.loads((out/'cache.json').read_text()); lines.append(f'| {spec["job"]} cache | {obj["seconds"]:.1f} | 冻结日向量 |')
    by={r['job']:r for r in rows}; baseline=by['pre_100_F1']
    lines+=['','覆盖面趋势（25→50→100%，描述性比较）']
    for mode in ['F1','F2']: lines.append(mode+': '+' → '.join(f'{by[f"pre_{n}_{mode}"]["ic"]:.6f}' for n in [25,50,100]))
    lines+=['','100%覆盖面 F0 / F1 / F2: '+' / '.join(f'{by[n]["ic"]:.6f}' for n in ['F0','pre_100_F1','pre_100_F2']), '', '消融相对100% F1的验证IC差：']
    for n in ['no_scale','K60','patch5','rank_loss']: lines.append(f'- {n}: {by[n]["ic"]-baseline["ic"]:+.6f}；ex口径 {by[n]["ex_ic"]-baseline["ex_ic"]:+.6f}')
    lines+=['','10M预算更新（工程基准，没有运行10M训练网格）', '', '```json',json.dumps(bench,indent=2),'```','','并行加载200步基准及与D阶段热读对照：','```json',json.dumps(loading,indent=2),'```','','1M F2原预算按实测新/旧吞吐比投影为 '+str(json.loads((CODE/'budget.json').read_text())['1M']['F2_grid_hours']/loading['ratio'])+' 小时；预训练/缓存采用本次实际完整运行耗时，不用F2增益代替实测。10M加载并行增益未单独测量，维持上列保守预算，不声称同幅加速。','', '排名损失：r_i=0.5+Σ_j sigmoid((p_i-p_j)/0.1)，L=1−Pearson(r,真实rank)。仅同日1024只股票计算，替代MSE，无测试集调参。','', '主网格预训练批1024，5分钟消融预训练批512；每格固定3轮，监督等效批1024。排名/K60/no_scale/patch5统一F1作受控比较。','', '缓存、预训练和微调耗时分别保存在各任务cache.json、pretrain.json及done.json；各任务stdout/stderr日志留存。停止于1M网格，等待架构师审核。']
    lines+=['','同条件热读对照（首次新进程读数不能与旧热读直接等价）','```json',json.dumps(hot,indent=2),'```']
    (CODE/'GRID_E_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if not (ROOT/'summary.json').exists(): write_json(ROOT/'summary.json',dict(rows=rows,benchmark_10M=bench,loading=loading,hot=hot))

if __name__=='__main__': main()
