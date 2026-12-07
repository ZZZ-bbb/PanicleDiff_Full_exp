


from mmcv.utils import Registry

TRANSFORMER = Registry("Transformer")
MASK_ASSIGNERS = Registry("mask_assigner")
MATCH_COST = Registry("match_cost")


def build_match_cost(cfg):
    pass
    return MATCH_COST.build(cfg)


def build_assigner(cfg):
    pass
    return MASK_ASSIGNERS.build(cfg)


def build_transformer(cfg):
    pass
    return TRANSFORMER.build(cfg)
