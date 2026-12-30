from .verodepth import VeroDepth, VeroDepthLite

MODELS = {'verodepth': VeroDepth, 'verodepth_lite': VeroDepthLite}


def build_model(name, **params):
    if name not in MODELS:
        raise ValueError(f'Unknown model {name!r}; expected one of {sorted(MODELS)}')
    return MODELS[name](**params)


__all__ = ['VeroDepth', 'VeroDepthLite', 'build_model', 'MODELS']
