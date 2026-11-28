"""Load bench condcache .pt files outside ComfyUI: pack-specific tensor subclasses (GGMLTensor etc.) become plain tensors."""
import pickle, torch


class _Stub(torch.Tensor):
    pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except Exception:
            return type(name, (_Stub,), {"__setstate__": lambda self, st: None})


class _PM:
    Unpickler = _Unpickler
    load = pickle.load


def load(path):
    obj = torch.load(path, weights_only=False, pickle_module=_PM)
    def plain(x):
        return x.as_subclass(torch.Tensor) if torch.is_tensor(x) else x
    if isinstance(obj, list) and obj and isinstance(obj[0], list):
        return [[plain(c[0]), {k: plain(v) for k, v in c[1].items()}] for c in obj]
    return [plain(t) for t in obj]
