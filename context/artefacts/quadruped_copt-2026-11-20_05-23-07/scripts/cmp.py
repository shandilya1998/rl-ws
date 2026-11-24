import numpy as np
n=np.load('new.npz'); b=np.load('base.npz')
nk=set(n.files); bk=set(b.files)
print('only new:', sorted(nk-bk)); print('only base:', sorted(bk-nk))
def at(a,it,w=50):
    m=(a[:,0]>=it-w)&(a[:,0]<=it+w); return a[m,1].mean() if m.any() else np.nan
for k in ['Train|mean_reward']:
    print(k, 'new steps', n[k][0,0], n[k][-1,0], 'base', b[k][0,0], b[k][-1,0])
its=[100,500,1000,2000,3000,4000,6000,8000,9000,12000,20000]
common=sorted(nk&bk)
print('%-55s'%'tag', *['%9d'%i for i in its])
for k in common:
    for name,src in (('N',n),('B',b)):
        print('%-53s %s'%(k[:53],name), *['%9.3g'%at(src[k],i) for i in its])
