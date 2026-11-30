"""Minimal torch .pt (zip) reader into numpy, no torch needed."""
import zipfile, pickle, numpy as np, collections
DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64, 'IntStorage': np.int32,
      'BoolStorage': np.bool_, 'HalfStorage': np.float16, 'ByteStorage': np.uint8}
class _Storage:
    def __init__(self, name): self.name = name
def _rebuild(storage, offset, size, stride, *a):
    arr = storage
    if len(size) == 0: return arr[offset]
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=[s * arr.itemsize for s in stride]).copy()
def load(path):
    z = zipfile.ZipFile(path); root = z.namelist()[0].split('/')[0]
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == '_rebuild_tensor_v2': return _rebuild
            if name.endswith('Storage'): return _Storage(name)
            if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
            if mod.startswith('torch'):
                return lambda *a, **k: None
            try: return super().find_class(mod, name)
            except Exception: return lambda *a, **k: None
        def persistent_load(self, pid):
            _, st, key, loc, n = pid
            dt = DT.get(st.name, np.float32)
            return np.frombuffer(z.read(f'{root}/data/{key}'), dtype=dt)
    return U(z.open(f'{root}/data.pkl')).load()
