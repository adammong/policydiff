import sys,glob,numpy as np
from core import *
W=G/'weights/lab';C=clip(W/'fallAndGetUp1_subject1.npz');z=C[:,2]
if len(sys.argv)>1:pass
import torch
p=torch.load(W/'ppo-explicit-final.pt',map_location='cpu',weights_only=True)['imitationlab'];print(str(p)[:1500])
# get-ups: a stretch lying low, then tall again for a second
ups=[];i=0
while i<len(z)-60:
    if z[i]<.22:
        j=i
        while j<len(z)-50 and not (z[j:j+40]>.68).all(): j+=1
        if j<len(z)-50:
            s=max(k for k in range(i,j) if z[k]<.22);ups.append((max(i,s-25),j));i=j+40;continue
        break
    i+=1
print('get-ups (start,standing) s',[(a/50,b/50) for a,b in ups])
m=flat();fit_motors(m,LAB)
for l,st in(('ppo-explicit',['01min','02min','05min','10min','15min','20min','final']),('supermimic-explicit',['04min','05min','10min','final'])):
    for k in st:
        pol=LabTracker(W/f'{l}-{k}.pt');row=[]
        for a,b in ups:
            ref=C[a:b+40];q=track(m,pol,ref,(b-a)/50+3);row.append(f'{q[-50:,2].mean():.2f}{"*" if (q[-50:,2]>.6).all() else " "}')
        print(l,k,row,flush=True)
