"""Frozen nested pretraining stock coverage, stratified by code-derived board."""
import hashlib
import numpy as np
from .identity import digest

def coverage(store,fit,fraction,seed=20261128):
    if fraction not in [.25,.5,1.]: raise ValueError('Only registered coverage fractions are allowed')
    eligible=np.unique(store.sid[fit]); selected=[]; boards={}
    for board in sorted(np.unique(store.boards[eligible]).tolist()):
        group=eligible[store.boards[eligible]==board]
        ranked=sorted(group.tolist(),key=lambda i:(hashlib.sha256(f'{seed}:{store.symbols[i]}'.encode()).digest(),store.symbols[i]))
        n=len(ranked) if fraction==1 else max(1,int(len(ranked)*fraction))
        selected.extend(ranked[:n]); boards[str(board)]=dict(eligible=len(group),selected=n)
    selected=np.array(sorted(selected),np.int32); mask=np.zeros(len(store.symbols),bool); mask[selected]=True
    rows=np.asarray(fit)[mask[store.sid[fit]]]; endpoints=store.endpoints(rows)
    symbols=[store.symbols[i] for i in selected]
    return rows,endpoints,dict(fraction=fraction,seed=seed,boards=boards,stocks=len(selected),stock_days=len(rows),cross_targets=len(endpoints),symbols=symbols,symbols_sha256=digest(symbols),rule='per-board SHA256(seed:symbol) order; floor fraction, at least one in nonempty board; nested')
