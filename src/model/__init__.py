"""Model APIs, imported lazily so data feature code does not load every model."""

from importlib import import_module


__all__ = [
    "Encode",
    "ContextGuidedEncoder",
    "Hero",
    "HeroV2",
    "HeroWithoutAST",
    "HeroWithoutASTLP",
    "Lope",
    "Plain",
    "Sanvast",
    "Satie",
    "Syntax",
    "TripleFusionLightningModule",
]

_LAZY_IMPORTS = {
    "Encode": ("src.model.encode", "Encode"),
    "Plain": ("src.model.plain", "Plain"),
    "Satie": ("src.model.satie", "Satie"),
    "Syntax": ("src.model.syntax", "Syntax"),
    "Lope": ("src.model.lope", "Lope"),
    "Hero": ("src.model.hero", "Hero"),
    "HeroWithoutAST": ("src.model.hero", "HeroWithoutAST"),
    "HeroWithoutASTLP": ("src.model.hero", "HeroWithoutASTLP"),
    "ContextGuidedEncoder": ("src.model.context_encoder", "ContextGuidedEncoder"),
    "HeroV2": ("src.model.hero_v2", "HeroV2"),
    "Sanvast": ("src.model.sanvast", "Sanvast"),
    "TripleFusionLightningModule": (
        "src.model.triple_fusion_module",
        "TripleFusionLightningModule",
    ),
}


def __getattr__(name: str):
    try:
        module_name, attribute_name = _LAZY_IMPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
