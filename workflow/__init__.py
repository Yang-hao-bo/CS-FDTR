"""Reusable two-stage FDTR thermal-property mapping workflow.

User-facing functionality is organized into two modules:

- :mod:`workflow.pointwise_fitting` for incremental pointwise FDTR fitting;
- :mod:`workflow.cs_reconstruction` for independent DCT-FISTA reconstruction.
"""

__version__ = "0.4.15"
__all__ = ["pointwise_fitting", "cs_reconstruction"]
