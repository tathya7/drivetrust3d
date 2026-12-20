"""Thin wrappers around frozen backbones (VGGT, DVGT, MapAnything, pi3). They never train."""


def load_backbone(cfg: dict, device: str = "auto"):
    """A backbone from an experiment config's `backbone` block: name and optional checkpoint."""
    if cfg["name"] == "vggt":
        from drivetrust3d.backbones.vggt import VGGTBackbone

        return VGGTBackbone(cfg.get("checkpoint", "facebook/VGGT-1B"), device=device)
    if cfg["name"] in ("pi3", "pi3x"):
        from drivetrust3d.backbones.pi3 import Pi3Backbone

        default = "yyfz233/Pi3X" if cfg["name"] == "pi3x" else "yyfz233/Pi3"
        backbone = Pi3Backbone(cfg.get("checkpoint", default), device=device, conditions=cfg.get("conditions", ()))
        if backbone.name != cfg["name"]:
            raise ValueError(f"backbone name {cfg['name']!r} does not match checkpoint {backbone.checkpoint!r}")
        return backbone
    raise ValueError(f"Unknown backbone {cfg['name']!r}")
