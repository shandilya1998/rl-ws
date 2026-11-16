import zipfile, pickle, numpy as np, sys, collections
DT={'FloatStorage':np.float32,'DoubleStorage':np.float64,'LongStorage':np.int64,'IntStorage':np.int32,'BoolStorage':np.bool_,'HalfStorage':np.float16}
def load(path):
    z=zipfile.ZipFile(path); root=[n for n in z.namelist() if n.endswith('data.pkl')][0][:-len('data.pkl')]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name=='_rebuild_tensor_v2':
                def rb(storage, offset, size, stride, *a):
                    arr=storage
                    if len(size)==0: return arr[offset]
                    return np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=[s*arr.itemsize for s in stride]).copy()
                return rb
            if name=='_rebuild_parameter':
                return lambda data,*a: data
            if name=='OrderedDict': return collections.OrderedDict
            if mod.startswith('torch') and name.endswith('Storage'): return name
            if mod=='torch' and name in('float32','float64'): return name
            try: return super().find_class(mod,name)
            except Exception: return lambda *a,**k: None
        def persistent_load(self, pid):
            _, stype, key, loc, numel = pid
            stype = stype if isinstance(stype,str) else 'FloatStorage'
            return np.frombuffer(z.read(f'{root}data/{key}'), dtype=DT.get(stype,np.float32))
    return U(z.open(root+'data.pkl')).load()
if __name__=='__main__':
    import glob
    R='/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-10-22_11-03-57'
    for it in [0,1000,2000,3000,4000,5000,6000,7000]:
        sd=load(f'{R}/model_{it}.pt')['model_state_dict']
        if it==0:
            for k,v in sd.items(): print(k, getattr(v,'shape',v))
        a0=sd['actor.0.weight']; nenc=sd['estimator.%d.weight'%max(int(k.split('.')[1]) for k in sd if k.startswith('estimator.') and k.endswith('weight'))].shape[0]
        enc_cols=a0[:,-nenc:]; obs_cols=a0[:,:-nenc]
        est_last=[k for k in sd if k.startswith('estimator') and k.endswith('weight')]
        print(it,'actor0 obs-col norm %.2f  enc-col norm %.2f'%(np.linalg.norm(obs_cols),np.linalg.norm(enc_cols)),
              ' est W norms',[round(float(np.linalg.norm(sd[k])),2) for k in est_last], ' std', np.round(sd.get('std',np.array([np.nan])),3)[:3], 'actor last norm %.2f'%np.linalg.norm(sd[[k for k in sd if k.startswith('actor.') and k.endswith('weight')][-1]]))
