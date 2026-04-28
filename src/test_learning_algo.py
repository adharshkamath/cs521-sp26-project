"""
Standalone tests for three parts of the active learning algorithm:

  1. get_safety_cex_simpl  — samples inside True-labeled leaf paths
  2. get_m_cex             — samples just outside True-labeled leaf paths
  3. resolve_conflicts     — flips True→False for safe points near unsafe points

Run from the src/ directory:
    cd src && python test_learning_algo.py

No CARLA or Gurobi required. gurobipy / z3 are NOT imported by the
functions under test (only ConfigSampler, ConflictResolver, and the
pure-numpy helpers in DTreeTester are used here).
"""

import sys
import os

# Allow bare imports like `from config_sampler import ...`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Stub out heavy optional dependencies that are not exercised by the
# functions under test (get_safety_cex_simpl, get_m_cex, _already_tested_similar_cex,
# resolve_conflicts).  This allows the test to run without a Gurobi or Z3 install.
from unittest.mock import MagicMock
for _mod in ("gurobipy", "z3"):
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

import numpy as np
from math import floor
from config_sampler import ConfigSampler
from dtree_tester import DTreeTester, CONFIG_EPSILONS
from conflict_resolver import ConflictResolver

# ── Shared constants ────────────────────────────────────────────────────────
# CONFIG_VARS order (matches conflict resolver zip): fog_density, npc_speed,
# cloudiness, sun_altitude_angle, precipitation
VARS = list(ConfigSampler.CONFIG_VARS.keys())
GLOBAL = ConfigSampler.CONFIG_VARS   # {var: (lb, ub)}
EPSILONS = CONFIG_EPSILONS
BUCKETS = ConflictResolver.CONFLICT_BUCKET


def make_sampler(seed=0):
    return ConfigSampler(seed=seed)


def make_tester(seed=0):
    return DTreeTester(config_sampler=make_sampler(seed))


# ════════════════════════════════════════════════════════════════════════════
# 1. SAFETY CEX — get_safety_cex_simpl
#
# Contract:
#   • Only sample from paths where label == True.
#   • Every returned config must satisfy ALL constraints of its source path.
#   • Exactly `num` configs are returned per True path.
# ════════════════════════════════════════════════════════════════════════════

def _in_path(config, path_key):
    """Return True if config satisfies every constraint in path_key."""
    for var, op, val in path_key:
        if op == "<=" and config[var] > val:
            return False
        if op == ">" and config[var] <= val:
            return False
    return True


def test_safety_cex_only_from_true_paths():
    """No sample should come from a False-labeled path."""
    path_bounds = {
        (("npc_speed", "<=", 2.0),): False,    # False path  — npc_speed in [0, 2]
        (("npc_speed", ">", 2.0),): True,       # True path   — npc_speed in (2, 10]
    }
    tester = make_tester()
    samples = tester.get_safety_cex_simpl(path_bounds, num=20, random=False)
    assert len(samples) == 20, f"Expected 20 samples (1 True path × num=20), got {len(samples)}"
    for s in samples:
        assert s["npc_speed"] > 2.0, (
            f"Sample {s} violates True path constraint npc_speed > 2.0"
        )
    print("PASS test_safety_cex_only_from_true_paths")


def test_safety_cex_respects_upper_bound():
    """Samples must not exceed the <= bound on a constrained variable."""
    path_bounds = {
        (("fog_density", "<=", 40.0),): True,
    }
    tester = make_tester()
    samples = tester.get_safety_cex_simpl(path_bounds, num=50, random=True)
    assert len(samples) == 50
    for s in samples:
        assert s["fog_density"] <= 40.0, (
            f"Sample {s} violates fog_density <= 40.0"
        )
    print("PASS test_safety_cex_respects_upper_bound")


def test_safety_cex_respects_lower_bound():
    """Samples must satisfy the > bound on a constrained variable."""
    path_bounds = {
        (("sun_altitude_angle", ">", 30.0),): True,
    }
    tester = make_tester()
    samples = tester.get_safety_cex_simpl(path_bounds, num=30, random=True)
    assert len(samples) == 30
    for s in samples:
        assert s["sun_altitude_angle"] > 30.0, (
            f"Sample {s} violates sun_altitude_angle > 30.0"
        )
    print("PASS test_safety_cex_respects_lower_bound")


def test_safety_cex_respects_multi_constraint_path():
    """All constraints in a multi-variable path must be satisfied jointly."""
    path_bounds = {
        (
            ("fog_density", "<=", 30.0),
            ("npc_speed", ">", 3.0),
            ("precipitation", "<=", 50.0),
        ): True,
    }
    tester = make_tester()
    samples = tester.get_safety_cex_simpl(path_bounds, num=30, random=False)
    assert len(samples) == 30
    for s in samples:
        assert s["fog_density"] <= 30.0, f"fog_density out of range: {s}"
        assert s["npc_speed"] > 3.0, f"npc_speed out of range: {s}"
        assert s["precipitation"] <= 50.0, f"precipitation out of range: {s}"
    print("PASS test_safety_cex_respects_multi_constraint_path")


def test_safety_cex_returns_nothing_when_all_false():
    """With all paths False, no safety CEX should be returned."""
    path_bounds = {
        (("npc_speed", "<=", 5.0),): False,
        (("npc_speed", ">", 5.0),): False,
    }
    tester = make_tester()
    samples = tester.get_safety_cex_simpl(path_bounds, num=10, random=True)
    assert len(samples) == 0, f"Expected 0 samples, got {len(samples)}"
    print("PASS test_safety_cex_returns_nothing_when_all_false")


def test_safety_cex_multiple_true_paths_combined():
    """
    Two True paths each produce `num` samples; one False path produces 0.
    Total = 2 * num.
    """
    path_bounds = {
        (("npc_speed", "<=", 3.0),): True,                                  # True path 1
        (("npc_speed", ">", 3.0), ("fog_density", "<=", 50.0)): True,       # True path 2
        (("npc_speed", ">", 3.0), ("fog_density", ">", 50.0)): False,       # False path
    }
    num = 7
    tester = make_tester()
    samples = tester.get_safety_cex_simpl(path_bounds, num=num, random=True)
    assert len(samples) == num * 2, (
        f"Expected {num * 2} total samples (2 True paths × {num}), got {len(samples)}"
    )
    # First num samples come from path 1: npc_speed <= 3.0
    for s in samples[:num]:
        assert s["npc_speed"] <= 3.0, f"Path-1 sample {s} violates npc_speed <= 3.0"
    # Next num samples come from path 2: npc_speed > 3.0 AND fog_density <= 50.0
    for s in samples[num:]:
        assert s["npc_speed"] > 3.0, f"Path-2 sample {s} violates npc_speed > 3.0"
        assert s["fog_density"] <= 50.0, f"Path-2 sample {s} violates fog_density <= 50.0"
    print("PASS test_safety_cex_multiple_true_paths_combined")


# ════════════════════════════════════════════════════════════════════════════
# 2. MAXIMALITY CEX — get_m_cex
#
# Contract:
#   • For a True path with lb_i > global_lb_i: sample fog in [lb-delta, lb-eps].
#   • For a True path with ub_i < global_ub_i: sample in [ub+eps, ub+delta].
#   • Skip the lower side when lb == global_lb (no room below).
#   • Skip the upper side when ub == global_ub (no room above).
#   • Return 0 candidates when all paths are False.
#   • _already_tested_similar_cex skips regions already tested with label False.
# ════════════════════════════════════════════════════════════════════════════

def test_m_cex_lower_side_sampling():
    """
    For a variable whose lb > global_lb, candidates must appear in [lb-delta, lb-eps].

    fog_density path: (20, 60].  eps=1.0, delta=5.0.
    Expected lower-side interval: [15.0, 19.0].
    """
    lb, ub = 20.0, 60.0
    path_bounds = {
        (("fog_density", ">", lb), ("fog_density", "<=", ub)): True,
    }
    tester = make_tester()
    eps = EPSILONS["fog_density"]      # 1.0
    delta = BUCKETS["fog_density"]     # 5.0

    m_cexs = tester.get_m_cex(path_bounds, num=50, random=True, previous_m_cexs=[])
    lower_side = [c for c in m_cexs if lb - delta <= c["fog_density"] < lb - eps]
    assert len(lower_side) > 0, (
        f"Expected some samples in lower interval [{lb-delta}, {lb-eps}) for fog_density. "
        f"Got fog_density values: {sorted(c['fog_density'] for c in m_cexs)}"
    )
    # No lower-side sample should be inside the True path (fog_density >= lb)
    for s in lower_side:
        assert s["fog_density"] < lb, (
            f"Lower-side sample {s['fog_density']} is inside the safe region (>= {lb})"
        )
    print("PASS test_m_cex_lower_side_sampling")


def test_m_cex_upper_side_sampling():
    """
    For a variable whose ub < global_ub, candidates must appear in [ub+eps, ub+delta].

    fog_density path: (20, 60].  eps=1.0, delta=5.0.
    Expected upper-side interval: [61.0, 65.0].
    """
    lb, ub = 20.0, 60.0
    path_bounds = {
        (("fog_density", ">", lb), ("fog_density", "<=", ub)): True,
    }
    tester = make_tester()
    eps = EPSILONS["fog_density"]      # 1.0
    delta = BUCKETS["fog_density"]     # 5.0

    m_cexs = tester.get_m_cex(path_bounds, num=50, random=True, previous_m_cexs=[])
    upper_side = [c for c in m_cexs if ub + eps <= c["fog_density"] <= ub + delta]
    assert len(upper_side) > 0, (
        f"Expected some samples in upper interval [{ub+eps}, {ub+delta}] for fog_density. "
        f"Got fog_density values: {sorted(c['fog_density'] for c in m_cexs)}"
    )
    # No upper-side sample should be inside the True path (fog_density <= ub)
    for s in upper_side:
        assert s["fog_density"] > ub, (
            f"Upper-side sample {s['fog_density']} is inside the safe region (<= {ub})"
        )
    print("PASS test_m_cex_upper_side_sampling")


def test_m_cex_skips_lower_side_at_global_min():
    """
    When lb == global_lb for a variable, no room exists below → lower side skipped.
    Only upper-side samples (npc_speed in [ub+eps, ub+delta]) should appear.

    npc_speed path: (0.0, 3.0].  global_lb=0.0.  eps=0.1, delta=0.5.
    Expected upper interval only: [3.1, 3.5].
    """
    ub = 3.0
    path_bounds = {
        (("npc_speed", ">", 0.0), ("npc_speed", "<=", ub)): True,
    }
    tester = make_tester()
    eps = EPSILONS["npc_speed"]    # 0.1
    delta = BUCKETS["npc_speed"]   # 0.5

    m_cexs = tester.get_m_cex(path_bounds, num=50, random=False, previous_m_cexs=[])
    # All npc_speed values should be on the upper side: [ub+eps, ub+delta]
    for s in m_cexs:
        assert ub + eps <= s["npc_speed"] <= ub + delta, (
            f"npc_speed={s['npc_speed']} is not in the upper-side interval "
            f"[{ub+eps}, {ub+delta}] — lower-side should have been skipped"
        )
    print("PASS test_m_cex_skips_lower_side_at_global_min")


def test_m_cex_skips_upper_side_at_global_max():
    """
    When ub == global_ub, no room exists above → upper side skipped.
    Only lower-side samples should appear.

    fog_density path: (20, 100].  global_ub=100.0.  eps=1.0, delta=5.0.
    Expected lower interval only: [15.0, 19.0].
    """
    lb = 20.0
    path_bounds = {
        (("fog_density", ">", lb), ("fog_density", "<=", 100.0)): True,
    }
    tester = make_tester()
    eps = EPSILONS["fog_density"]    # 1.0
    delta = BUCKETS["fog_density"]   # 5.0

    m_cexs = tester.get_m_cex(path_bounds, num=50, random=True, previous_m_cexs=[])
    # All fog_density values should be on the lower side: [lb-delta, lb-eps]
    for s in m_cexs:
        assert lb - delta <= s["fog_density"] <= lb - eps, (
            f"fog_density={s['fog_density']} is not in the lower-side interval "
            f"[{lb-delta}, {lb-eps}] — upper side should have been skipped (ub==global_ub)"
        )
    print("PASS test_m_cex_skips_upper_side_at_global_max")


def test_m_cex_returns_nothing_for_all_false_paths():
    """All-False path_bounds → empty result."""
    path_bounds = {
        (("npc_speed", "<=", 5.0),): False,
        (("npc_speed", ">", 5.0),): False,
    }
    tester = make_tester()
    m_cexs = tester.get_m_cex(path_bounds, num=10, random=True, previous_m_cexs=[])
    assert len(m_cexs) == 0, f"Expected 0 maximality cexs, got {len(m_cexs)}"
    print("PASS test_m_cex_returns_nothing_for_all_false_paths")


def test_already_tested_similar_cex_detects_match():
    """
    _already_tested_similar_cex must return True when a prev_cex point lies
    strictly inside (lb, ub] on every dimension of cex_bounds.
    """
    tester = make_tester()
    # Lower-side region for fog_density in (20, 60] path:
    #   new bounds for fog_density = (lb-delta, lb-eps) = (15.0, 19.0)
    #   other vars: full global range
    cex_bounds = {
        "fog_density": (15.0, 19.0),
        "npc_speed": (GLOBAL["npc_speed"][0], GLOBAL["npc_speed"][1]),
        "cloudiness": (GLOBAL["cloudiness"][0], GLOBAL["cloudiness"][1]),
        "sun_altitude_angle": (GLOBAL["sun_altitude_angle"][0], GLOBAL["sun_altitude_angle"][1]),
        "precipitation": (GLOBAL["precipitation"][0], GLOBAL["precipitation"][1]),
    }
    prev_cex_inside = {
        "fog_density": 17.0,        # 15.0 < 17.0 <= 19.0  ✓
        "npc_speed": 5.0,           # 0.0 < 5.0 <= 10.0    ✓
        "cloudiness": 50.0,
        "sun_altitude_angle": 0.0,
        "precipitation": 50.0,
    }
    result = tester._already_tested_similar_cex(cex_bounds, [prev_cex_inside])
    assert result is True, (
        f"_already_tested_similar_cex should return True when prev_cex is inside bounds, got {result}"
    )
    print("PASS test_already_tested_similar_cex_detects_match")


def test_already_tested_similar_cex_rejects_outside_point():
    """
    Returns False when prev_cex is outside cex_bounds on at least one dimension.
    """
    tester = make_tester()
    cex_bounds = {
        "fog_density": (15.0, 19.0),
        "npc_speed": (GLOBAL["npc_speed"][0], GLOBAL["npc_speed"][1]),
        "cloudiness": (GLOBAL["cloudiness"][0], GLOBAL["cloudiness"][1]),
        "sun_altitude_angle": (GLOBAL["sun_altitude_angle"][0], GLOBAL["sun_altitude_angle"][1]),
        "precipitation": (GLOBAL["precipitation"][0], GLOBAL["precipitation"][1]),
    }
    prev_cex_outside = {
        "fog_density": 5.0,         # 5.0 NOT in (15.0, 19.0] → not similar
        "npc_speed": 5.0,
        "cloudiness": 50.0,
        "sun_altitude_angle": 0.0,
        "precipitation": 50.0,
    }
    result = tester._already_tested_similar_cex(cex_bounds, [prev_cex_outside])
    assert result is False, (
        f"_already_tested_similar_cex should return False for point outside bounds, got {result}"
    )
    print("PASS test_already_tested_similar_cex_rejects_outside_point")


def test_already_tested_similar_cex_strict_lower_boundary():
    """
    The check is `lb < prev_val <= ub` (strict lower, inclusive upper).
    A point exactly at lb should NOT be considered similar.
    """
    tester = make_tester()
    cex_bounds = {
        "fog_density": (15.0, 19.0),
        "npc_speed": (GLOBAL["npc_speed"][0], GLOBAL["npc_speed"][1]),
        "cloudiness": (GLOBAL["cloudiness"][0], GLOBAL["cloudiness"][1]),
        "sun_altitude_angle": (GLOBAL["sun_altitude_angle"][0], GLOBAL["sun_altitude_angle"][1]),
        "precipitation": (GLOBAL["precipitation"][0], GLOBAL["precipitation"][1]),
    }
    prev_cex_at_lb = {
        "fog_density": 15.0,        # exactly at lb — strict check: 15.0 < 15.0 is False
        "npc_speed": 5.0,
        "cloudiness": 50.0,
        "sun_altitude_angle": 0.0,
        "precipitation": 50.0,
    }
    result = tester._already_tested_similar_cex(cex_bounds, [prev_cex_at_lb])
    assert result is False, (
        f"Point exactly at lb should fail strict lower check, got {result}"
    )
    print("PASS test_already_tested_similar_cex_strict_lower_boundary")


def test_m_cex_skips_region_with_known_false_result():
    """
    When a previous m_cex falls inside the lower-side region, get_m_cex should
    skip that region entirely — reducing the total number of candidates.

    Strategy: run once with no previous cexs (baseline count), then run again
    passing a previous cex that covers the lower-side region; the second run
    should produce fewer candidates.
    """
    lb, ub = 20.0, 60.0
    path_bounds = {
        (("fog_density", ">", lb), ("fog_density", "<=", ub)): True,
    }
    tester = make_tester(seed=1)
    eps = EPSILONS["fog_density"]     # 1.0
    delta = BUCKETS["fog_density"]    # 5.0

    baseline = tester.get_m_cex(path_bounds, num=10, random=True, previous_m_cexs=[])

    # A previous m_cex that sits in the lower-side interval for fog_density
    prev_in_lower = {
        "fog_density": 17.0,    # in (15.0, 19.0]
        "npc_speed": 5.0,
        "cloudiness": 50.0,
        "sun_altitude_angle": 0.0,
        "precipitation": 50.0,
    }
    tester2 = make_tester(seed=1)
    reduced = tester2.get_m_cex(
        path_bounds, num=10, random=True, previous_m_cexs=[prev_in_lower]
    )
    assert len(reduced) < len(baseline), (
        f"Expected fewer candidates when lower-side region is already tested. "
        f"Baseline: {len(baseline)}, reduced: {len(reduced)}"
    )
    print("PASS test_m_cex_skips_region_with_known_false_result")


# ════════════════════════════════════════════════════════════════════════════
# 3. CONFLICT RESOLUTION — resolve_conflicts
#
# Data-point format: [fog_density, npc_speed, cloudiness, sun_altitude_angle,
#                     precipitation, "true"/"false"]
#
# Contract:
#   • If a "true" point is in the same bucket as a "false" point on ALL dims,
#     the "true" point is flipped to "false".
#   • "false" points are never changed.
#   • Points in different buckets on any dimension are not in conflict.
#   • Bucket membership: floor(x / bucket_size) == floor(y / bucket_size).
#
# BUCKET sizes: fog=5.0, npc=0.5, cloud=5.0, sun=5.0, prec=5.0
# ════════════════════════════════════════════════════════════════════════════

def make_point(fog, npc, cloud, sun, prec, label):
    """Build a dataset row in the format expected by ConflictResolver."""
    return [fog, npc, cloud, sun, prec, label]


def test_conflict_same_bucket_all_dims_flips_true():
    """
    Two points in the same bucket on every dimension, with opposite labels →
    the True point must be flipped to False.

    fog: floor(2/5)==floor(4/5)==0  ✓
    npc: floor(0.2/0.5)==floor(0.4/0.5)==0  ✓
    cld: floor(3/5)==floor(4/5)==0  ✓
    sun: floor(1/5)==floor(3/5)==0  ✓
    prc: floor(2/5)==floor(4/5)==0  ✓
    """
    safe   = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")
    unsafe = make_point(4.0, 0.4, 4.0, 3.0, 4.0, "false")
    resolver = ConflictResolver()
    resolved = resolver.resolve_conflicts([safe, unsafe])
    safe_out = next(r for r in resolved if r[:-1] == safe[:-1])
    assert safe_out[-1] == "false", (
        f"Expected True point to be flipped to False, got {safe_out[-1]}"
    )
    print("PASS test_conflict_same_bucket_all_dims_flips_true")


def test_conflict_different_bucket_on_one_dim_no_flip():
    """
    Points that differ by more than one bucket on fog_density must NOT conflict,
    so the True point stays True.

    fog: floor(2/5)==0, floor(7/5)==1  → different buckets → no conflict.
    """
    safe   = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")
    unsafe = make_point(7.0, 0.4, 4.0, 3.0, 4.0, "false")
    resolver = ConflictResolver()
    resolved = resolver.resolve_conflicts([safe, unsafe])
    safe_out = next(r for r in resolved if r[:-1] == safe[:-1])
    assert safe_out[-1] == "true", (
        f"Expected True point to remain True (no conflict), got {safe_out[-1]}"
    )
    print("PASS test_conflict_different_bucket_on_one_dim_no_flip")


def test_conflict_only_conflicting_true_point_flipped():
    """
    Two True points, one False.
    Conflicting True → flipped.  Non-conflicting True → unchanged.
    """
    safe_conflict  = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")   # same bucket as unsafe
    safe_no_conf   = make_point(20.0, 5.0, 60.0, 40.0, 30.0, "true") # far from unsafe
    unsafe         = make_point(4.0, 0.4, 4.0, 3.0, 4.0, "false")

    resolver = ConflictResolver()
    resolved = resolver.resolve_conflicts([safe_conflict, safe_no_conf, unsafe])

    out_conflict = next(r for r in resolved if r[:-1] == safe_conflict[:-1])
    assert out_conflict[-1] == "false", (
        f"Expected conflicting True to be flipped, got {out_conflict[-1]}"
    )

    out_no_conf = next(r for r in resolved if r[:-1] == safe_no_conf[:-1])
    assert out_no_conf[-1] == "true", (
        f"Expected non-conflicting True to remain True, got {out_no_conf[-1]}"
    )
    print("PASS test_conflict_only_conflicting_true_point_flipped")


def test_conflict_false_points_never_flipped():
    """
    False points must not be flipped, even when they conflict with True points.
    (resolve_conflicts only touches True → False direction.)
    """
    safe   = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")
    unsafe = make_point(4.0, 0.4, 4.0, 3.0, 4.0, "false")
    resolver = ConflictResolver()
    resolved = resolver.resolve_conflicts([safe, unsafe])
    unsafe_out = next(r for r in resolved if r[:-1] == unsafe[:-1])
    assert unsafe_out[-1] == "false", (
        f"Expected False point to remain False, got {unsafe_out[-1]}"
    )
    print("PASS test_conflict_false_points_never_flipped")


def test_conflict_same_label_no_conflict():
    """
    Two points in the same bucket but with the same label must not produce a conflict.
    """
    safe1 = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")
    safe2 = make_point(4.0, 0.4, 4.0, 3.0, 4.0, "true")
    resolver = ConflictResolver()
    resolved = resolver.resolve_conflicts([safe1, safe2])
    for r in resolved:
        assert r[-1] == "true", (
            f"Expected both True points to remain True (same label → no conflict), got {r}"
        )
    print("PASS test_conflict_same_label_no_conflict")


def test_conflict_bucket_boundary_exact():
    """
    Bucket edge: floor(4.9/5)==0, floor(5.0/5)==1  → different buckets → no flip.
    """
    safe   = make_point(4.9, 0.2, 3.0, 1.0, 2.0, "true")
    unsafe = make_point(5.0, 0.4, 4.0, 3.0, 4.0, "false")
    resolver = ConflictResolver()
    resolved = resolver.resolve_conflicts([safe, unsafe])
    safe_out = next(r for r in resolved if r[:-1] == safe[:-1])
    assert safe_out[-1] == "true", (
        f"Points 4.9 and 5.0 are in different buckets — expected no flip, got {safe_out[-1]}"
    )
    print("PASS test_conflict_bucket_boundary_exact")


def test_check_conflict_unit():
    """
    Direct unit test of check_conflict covering all three logical branches.
    """
    resolver = ConflictResolver()

    # Same bucket ALL dims, different labels → True
    dp_true  = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")
    dp_false = make_point(4.0, 0.4, 4.0, 3.0, 4.0, "false")
    assert resolver.check_conflict(dp_true, dp_false) is True, (
        "Same bucket all dims, different labels should be a conflict"
    )

    # Same bucket all dims, same labels → False
    dp_true2 = make_point(4.0, 0.4, 4.0, 3.0, 4.0, "true")
    assert resolver.check_conflict(dp_true, dp_true2) is False, (
        "Same label should never be a conflict"
    )

    # Different bucket on fog (dim 0), different labels → False
    dp_fog_diff = make_point(7.0, 0.4, 4.0, 3.0, 4.0, "false")  # floor(7/5)=1
    assert resolver.check_conflict(dp_true, dp_fog_diff) is False, (
        "Different fog bucket should prevent conflict"
    )

    # Different bucket on npc (dim 1) only, different labels → False
    dp_npc_diff = make_point(4.0, 0.6, 4.0, 3.0, 4.0, "false")  # floor(0.6/0.5)=1
    assert resolver.check_conflict(dp_true, dp_npc_diff) is False, (
        "Different npc bucket should prevent conflict"
    )

    print("PASS test_check_conflict_unit")


def test_conflict_requires_all_dims_to_match():
    """
    Conflict requires the SAME bucket on every single dimension simultaneously.
    A mismatch on even one dimension is sufficient to prevent a flip.
    """
    resolver = ConflictResolver()
    # Make every dimension match except cloudiness
    # cloudiness: safe=3.0 (bucket 0), unsafe=8.0 (bucket 1)
    safe   = make_point(2.0, 0.2, 3.0, 1.0, 2.0, "true")
    unsafe = make_point(4.0, 0.4, 8.0, 3.0, 4.0, "false")  # cloud mismatch
    assert resolver.check_conflict(safe, unsafe) is False, (
        "Cloudiness bucket mismatch should prevent conflict despite all other dims matching"
    )
    resolved = resolver.resolve_conflicts([safe, unsafe])
    safe_out = next(r for r in resolved if r[:-1] == safe[:-1])
    assert safe_out[-1] == "true", (
        f"True point should not be flipped when cloudiness bucket differs, got {safe_out[-1]}"
    )
    print("PASS test_conflict_requires_all_dims_to_match")


# ════════════════════════════════════════════════════════════════════════════
# Runner
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n── Safety CEX (get_safety_cex_simpl) ────────────────────────────────")
    test_safety_cex_only_from_true_paths()
    test_safety_cex_respects_upper_bound()
    test_safety_cex_respects_lower_bound()
    test_safety_cex_respects_multi_constraint_path()
    test_safety_cex_returns_nothing_when_all_false()
    test_safety_cex_multiple_true_paths_combined()

    print("\n── Maximality CEX (get_m_cex) ───────────────────────────────────────")
    test_m_cex_lower_side_sampling()
    test_m_cex_upper_side_sampling()
    test_m_cex_skips_lower_side_at_global_min()
    test_m_cex_skips_upper_side_at_global_max()
    test_m_cex_returns_nothing_for_all_false_paths()
    test_already_tested_similar_cex_detects_match()
    test_already_tested_similar_cex_rejects_outside_point()
    test_already_tested_similar_cex_strict_lower_boundary()
    test_m_cex_skips_region_with_known_false_result()

    print("\n── Conflict Resolution (resolve_conflicts) ───────────────────────────")
    test_conflict_same_bucket_all_dims_flips_true()
    test_conflict_different_bucket_on_one_dim_no_flip()
    test_conflict_only_conflicting_true_point_flipped()
    test_conflict_false_points_never_flipped()
    test_conflict_same_label_no_conflict()
    test_conflict_bucket_boundary_exact()
    test_check_conflict_unit()
    test_conflict_requires_all_dims_to_match()

    print("\nAll tests passed.")
