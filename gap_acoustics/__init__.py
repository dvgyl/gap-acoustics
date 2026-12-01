"""Sound transmission through small openings: slits, holes and door gaps."""
from . import levels
from .air import Air
from .incidence import leak_area, leak_area_channel, sigma_tl, tau_diffuse
from .levels import sigma
from .partition import MassLawLeaf, MeasuredLeaf, door_R, leaf_for_Rw, rating_Rw, rating_STC, spectrum_terms
from .shapes import Branch, Door, HoleGap, Segment, SlitGap

__version__ = "0.1.0"

__all__ = [
    "Air", "Segment", "Branch", "SlitGap", "HoleGap", "Door", "MassLawLeaf", "MeasuredLeaf",
    "sigma", "sigma_tl", "tau_diffuse", "leak_area", "leak_area_channel",
    "door_R", "leaf_for_Rw", "rating_Rw", "rating_STC", "spectrum_terms", "levels",
]
