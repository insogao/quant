"""Summarize the authorized 27-job queue; only committed validation artifacts."""
import json,math
from pathlib import Path
import numpy as np
import polars as pl
from ...benchmark import hac
from ..common import CODE,write_json,sha256
from .job_specs import jobs
from .identity import build,verify

from .trials import RUNS
ROOT=RUNS

def main():
    rows=[]; documents={}; manifests={}; specs=jobs()
    for spec in specs:
        name=spec['job']; cfg=spec['config']; folder=ROOT/name
        pre=ROOT/spec['pretrained']/'best.pt' if spec.get('pretrained') else None
        manifest=build(cfg,name,pre); done=json.loads((folder/'done.json').read_text()); verify(done,manifest)
        result=done['result']; documents[name]=result; manifests[name]=manifest.digest()
        elapsed=sum(json.loads(f.read_text())['seconds'] for f in folder.glob('execution_session_*.json'))
        r=dict(job=name,kind=cfg.kind,mode=cfg.mode,coverage=cfg.coverage,best_epoch=result['best_epoch']+1,epochs=result['epochs'],seconds=elapsed,optimizer_steps=result['global_optimizer_steps'],manifest_sha256=manifest.digest(),done_sha256=sha256(folder/'done.json'))
        if cfg.kind=='pretrain': r.update(ssl_loss=result['best_score'],all=None,ex_open_limit=None)
        else:
            best=next(h for h in result['history'] if h['epoch']==result['best_epoch'])['validation']
            r['fixed_epochs']={str(e+1):next((h['validation'] for h in result['history'] if h['epoch']==e),None) for e in [2,7]}
            r.update(all=best['all'],ex_open_limit=best['ex_open_limit'],daily_file=best['daily_file'],ssl_loss=documents[spec['pretrained']]['best_score'] if spec.get('pretrained') else None)
        rows.append(r)
    by={r['job']:r for r in rows}
    def paired(a,b,scope='all'):
        left=pl.read_parquet(by[a]['daily_file']).filter(pl.col('scope')==scope).select('day','ic')
        right=pl.read_parquet(by[b]['daily_file']).filter(pl.col('scope')==scope).select('day',pl.col('ic').alias('reference_ic'))
        z=left.join(right,on='day',how='inner').sort('day')
        if len(z)!=len(left): raise ValueError('Paired validation calendar mismatch')
        d=(z['ic']-z['reference_ic']).to_numpy()
        return dict(candidate=a,reference=b,scope=scope,mean_daily_delta=float(d.mean()),paired_hac6_t=hac(d,6),days=len(d))
    pairs=[]
    for mode in ['F1','F2']:
        for a,b in [(f'pre_100_{mode}','F0'),(f'pre_50_{mode}',f'pre_25_{mode}'),(f'pre_100_{mode}',f'pre_50_{mode}')]:
            pairs.extend(paired(a,b,s) for s in ['all','ex_open_limit'])
    for a,b in [('pre_100_F1','random_frozen_F1'),('pre_100_F2','pre_100_F1')]+[(x,'pre_100_F1') for x in ['no_scale','patch5','K60','rank_loss']]: pairs.extend(paired(a,b,s) for s in ['all','ex_open_limit'])
    main_pairs=[paired('pre_100_F1','random_frozen_F1'),paired('pre_100_F2','F0')]
    main_pairs += [paired(f'pre_{a}_{m}',f'pre_{b}_{m}') for m in ['F1','F2'] for a,b in [(50,25),(100,50)]]
    main_pairs += [dict(candidate=r['job'],reference='L3',scope='all',mean_daily_delta=r['all']['delta_ic'],paired_hac6_t=r['all']['paired_hac6_t']) for r in rows[:17] if r['all'] is not None]
    order=sorted(range(len(main_pairs)),key=lambda i:math.erfc(abs(main_pairs[i]['paired_hac6_t'])/math.sqrt(2)))
    adjusted=0.
    for j,i in enumerate(order):
        raw=math.erfc(abs(main_pairs[i]['paired_hac6_t'])/math.sqrt(2)); adjusted=max(adjusted,min(1.,raw*(len(order)-j))); main_pairs[i].update(p_two_sided_normal=raw,holm_p=adjusted)
    noise={name:dict(seeds=[by[name+s]['all']['ic'] for s in ['', '_s20261129','_s20261130']],std=float(np.std([by[name+s]['all']['ic'] for s in ['', '_s20261129','_s20261130']],ddof=1))) for name in ['F0','pre_100_F1','pre_100_F2','random_frozen_F1']}
    budget=json.loads((CODE/'engineering_v2/results/v12_budget.json').read_text())['1M']
    actual=sum(r['seconds'] for r in rows)/3600
    report=dict(protocol='v1.2',engineering='engineering_v2',fold=2025,horizon=5,dtype='float16',test_access=False,holdout_access=False,runs=rows,paired_comparisons=pairs,preregistered_holm=main_pairs,seed_noise=noise,total_execution_hours=actual,budget=budget,decision='Architect decides whether to enter 10M; no 10M grid is launched')
    write_json(ROOT/'grid_summary.json',report)
    lines=['# 1M H5 网格结果（engineering_v2 / v1.2）','','仅2025折训练和2024验证；没有读取测试或封存数据。最佳轮次按all验证日均IC选择；预训练按自监督验证损失选择。轮次从1开始。','', '|运行|all IC|all HAC6 t|ex IC|ex HAC6 t|ΔL3 all / 配对t|ΔL3 ex / 配对t|最佳轮次|SSL验证损失|耗时min|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x): return '—' if x is None else f'{x:.6f}'
    for r in rows:
        a=r['all']; e=r['ex_open_limit']
        vals=[r['job'],fmt(a['ic']) if a else '—',fmt(a['hac6_t']) if a else '—',fmt(e['ic']) if e else '—',fmt(e['hac6_t']) if e else '—',f"{a['delta_ic']:.6f} / {a['paired_hac6_t']:.3f}" if a else '—',f"{e['delta_ic']:.6f} / {e['paired_hac6_t']:.3f}" if e else '—',str(r['best_epoch']),fmt(r['ssl_loss']),f"{r['seconds']/60:.2f}"]
        lines.append('|'+ '|'.join(vals)+'|')
    lines+=['','## 模式、覆盖面及消融的配对差','', '|候选|参照|口径|日均IC差|配对HAC6 t|','|---|---|---|---:|---:|']
    for r in pairs: lines.append(f"|{r['candidate']}|{r['reference']}|{r['scope']}|{r['mean_daily_delta']:.6f}|{r['paired_hac6_t']:.3f}|")
    lines+=['','## 固定轮次（未到该轮则NA）','', '|运行|第3轮all/ex|第8轮all/ex|','|---|---:|---:|']
    for r in rows:
        if r['kind']=='fine':
            fixed=[('NA' if r['fixed_epochs'][e] is None else f"{r['fixed_epochs'][e]['all']['ic']:.6f}/{r['fixed_epochs'][e]['ex_open_limit']['ic']:.6f}") for e in ['3','8']]
            lines.append('|'+r['job']+'|'+'|'.join(fixed)+'|')
    lines+=['','## 预注册主比较与Holm','', '|候选|参照|IC差|HAC6 t|原始p|Holm p|','|---|---|---:|---:|---:|---:|']
    for r in main_pairs: lines.append(f"|{r['candidate']}|{r['reference']}|{r['mean_daily_delta']:.6f}|{r['paired_hac6_t']:.3f}|{r['p_two_sided_normal']:.6g}|{r['holm_p']:.6g}|")
    lines+=['','## 种子噪声地板','',json.dumps(noise,ensure_ascii=False),'','覆盖面与优化步数混杂；HAC不含训练随机性。决策仍归架构师。']
    lines+=['','## 进入10M的判定材料','', '沿用既有两项依据，未另设数值阈值，也不自动作出进入10M的决定：','', '1. 预训练是否优于F0：上表提供100% F1/F2相对F0的逐日配对差与HAC；random_frozen_F1用于区分预训练与随机日内特征的收益。','2. 覆盖面25→50→100%是否出现同向改善：分别提供F1/F2的两级配对差。重建损失下降不能单独代替下游IC改善证据。','', '这些是同一验证集上的探索性网格结果，不能替代冻结后的独立测试；本机L3 H5基准IC为0.105598457799。每个运行all/ex逐日IC原始文件及身份摘要均已保留。不同patch规格的SSL损失只用于各格内部选检查点。','', '## 耗时与预算','', f"实际累计执行耗时 {actual:.3f} 小时；不含30%余量预算 {budget['total_hours']:.3f} 小时，含余量 {budget['reserved_hours']:.3f} 小时。差额分别 {actual-budget['total_hours']:+.3f} / {actual-budget['reserved_hours']:+.3f} 小时。实际包含子进程启动、缓存、验证、失败/续跑会话；早停可能节省预算，CPU扫描并行造成IO争用。",'', '27个任务已完成，队列停止。10M仍待架构师决定。']
    (ROOT/'GRID_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__': main()
