"""adpitfalls: three checks for common pitfalls in multi-region and spatial single-cell atlases.

- spillover_audit: is a neighbour effect really the neighbour's own transcripts?
- shared_donor_check: do cross-region "shared" effects survive when donors are shared?
- yield_sensitivity: do per-gene disease results depend on RNA yield per nucleus?
"""
from .shared_donor import crossed_pooled_test, shared_donor_check
from .spillover import spill_signature, spillover_audit, strict_filter
from .yield_check import yield_sensitivity

__all__ = ["spillover_audit", "spill_signature", "strict_filter",
           "shared_donor_check", "crossed_pooled_test", "yield_sensitivity"]
__version__ = "0.1.0"
