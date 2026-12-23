import json,sys
import numpy as np
D=sys.argv[1];p=np.array(json.load(open(D+'/calib.json'))['p'])
y,x,r=p[3:6];cy,sy,cx,sx,cr,sr=np.cos(y),np.sin(y),np.cos(x),np.sin(x),np.cos(r),np.sin(r)
f=np.array([cx*cy,cx*sy,sx]);rt=np.array([sy,-cy,0]);up=np.cross(rt,f);R=np.stack([rt*cr+up*sr,up*cr-rt*sr,-f],1);F=150/np.tan(np.radians(p[6])/2)
def proj(X):
    c=(np.asarray(X)-p[:3])@R;return np.stack([200+F*c[...,0]/-c[...,2],150-F*c[...,1]/-c[...,2]],-1)
def back(u,v,z=0):
    d=R@np.array([(u-200)/F,(150-v)/F,-1]);return p[:3]+d*(z-p[2])/d[2]
def fit(res,x):
    x=np.array(x,float);l=1e-3
    for _ in range(300):
        e=res(x);J=np.stack([(res(x+h)-e)/1e-5 for h in np.eye(len(x))*1e-5],1);s=np.linalg.solve(J.T@J+l*np.eye(len(x)),-J.T@e)
        if (res(x+s)**2).sum()<(e**2).sum(): x=x+s;l*=.5
        else: l*=3
    return x,np.sqrt((res(x)**2).mean())
def box(x,w,l,z):  # corners in image order: back-left, back-right, front-left, front-right
    c,s=np.cos(x[2]),np.sin(x[2]);return np.array([[x[0]+a*w/2*c-b*l/2*s,x[1]+a*w/2*s+b*l/2*c,z] for b in(1,-1) for a in(-1,1)])
rims=[[(104,167.9),(162.1,170.6),(95.6,212.8),(160.9,216.9)],[(94.1,166.3),(151.9,166.9),(87.3,210.6),(152.3,211.9)]]
bots=[[(104.4,188),(160.6,191),(99,236.3),(159.8,239)],[(95.9,185.9),(150.9,187.3),(91,233.8),(151.6,234.4)]]
out={'basket':[],'cube':[]}
for k in(0,1):
    c=back(*np.mean(bots[k],0));q,e=fit(lambda x:np.concatenate([proj(box(x,x[3],x[4],x[5]))-rims[k],proj(box(x,x[3],x[4],0))-bots[k]]).ravel(),[c[0],c[1],0,.12,.12,.05])
    print('basket',k,np.round(q,4),'px',round(e,2));out['basket'].append(q.tolist())
fr=[[(208.1,66.5),(218,66.5),(207.8,74.7),(216.5,74.7)],[(212.3,68),(221.8,67.8),(211.5,76.2),(220.8,76.2)]]
for k in(0,1):
    c=back(*np.mean(fr[k][2:],0))
    def res(x):
        a=box(x,x[3],x[3],x[3]);b=box(x,x[3],x[3],0);return (proj(np.array([a[2],a[3],b[2],b[3]]))-fr[k]).ravel()
    q,e=fit(res,[c[0],c[1],0,.025]);print('cube',k,np.round(q,4),'px',round(e,2));out['cube'].append(q.tolist())
print('table',[np.round(back(*t)[:2],3).tolist() for t in[(75,36.5),(180,37.5),(282,45),(316,104),(393,276),(200,297),(14,291),(41,145)]])
print('end cube',np.round(back(131.9,200.6,.025),3),np.round(back(114.8,203,.025),3))
json.dump(out,open(D+'/scene.json','w'))
