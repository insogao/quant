"""Independent guardian contract only. Contains no sealed-data loading code.

The guardian must atomically consume the frozen protocol before any sealed read,
verify architect authorization, enforce 2026-10-01..2027-09-30 inclusive and
write its own append-only receipt with protocol, input and output hashes.
Return (bond_stock_frame, full_daily_residual_panel, S4 paired daily excess).
S4 must use frozen 2026 L3Rank_hold_resid5 booster + train imputation metadata,
the original minute features, K20 and the carry tick-cost ledger. No fitting.
The 316-stock capture cannot stand in for the full-A S5 peer universe.
Missing full-universe inputs => not estimable; never fabricate peer residuals.
An adapter implementing this interface is separately reviewed and frozen by
the guardian. This module deliberately has no import path or user path bypass.
"""
def read_guarded_bundle(protocol):
    raise PermissionError('Sealed data remain closed. Independent guardian adapter and authorization receipt are required; no market files were read.')
