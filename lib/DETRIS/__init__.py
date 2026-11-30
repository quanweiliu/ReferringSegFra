"""DETRIS VPRef adapter. See LICENSE and dinov2/LICENSE."""


def detris(pretrained="", args=None):
    from .segmentation import detris as build
    return build(pretrained=pretrained, args=args)


__all__ = ["detris"]
