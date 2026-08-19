"""A reusable multi-symbol, multi-configuration sweep harness.

``scripts/ablate_features.py`` and ``scripts/compare_pooling.py`` are each
hard-wired one-off investigation scripts; repeating either across fifteen
symbols meant editing a script and reconciling its output by hand. This
package is the missing instrument, not a run -- see :mod:`~pyquant.experiments.sweep`.
"""
