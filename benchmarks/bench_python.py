#!/usr/bin/env python3
"""Independent Python/SciPy/HiGHS reference oracle and benchmark for dcopf-rs.

Computes exact DC susceptance factorization, PTDF, N-1 LODF (with Tarjan
multigraph bridge detection), base-case and N-1 Security-Constrained DC-OPF
via scipy.optimize.linprog(method="highs"), exact LMP = Energy + Congestion
decomposition, Hogan merchandising surplus audit, multi-hour dispatch, and
analytic/HC1/Newey-West/CR1 OLS econometrics.

Also verifies independent pandas + SciPy calibration of real U.S. EIA Form 860
and Form 923 empirical generator data when $REAL_DATA_DIR is populated.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linprog
from scipy.stats import chi2
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist


@dataclass(frozen=True)
class PowerGridSpec:
    name: str
    base_mva: float
    # rows: (id, pd_mw)
    buses: tuple[tuple[int, float], ...]
    slack_bus_id: int
    # rows: (from_bus, to_bus, r_pu, x_pu, tap_ratio, shift_deg, rate_a, rate_b, rate_c)
    branches: tuple[tuple[int, int, float, float, float, float, float, float, float], ...]
    # rows: (bus_id, fuel_type, p_min_mw, p_max_mw, mc)
    generators: tuple[tuple[int, str, float, float, float], ...]


IEEE14 = PowerGridSpec(
    name="IEEE 14-bus",
    base_mva=100.0,
    slack_bus_id=1,
    buses=(
        (1, 0.0), (2, 21.7), (3, 94.2), (4, 47.8), (5, 7.6),
        (6, 11.2), (7, 0.0), (8, 0.0), (9, 29.5), (10, 9.0),
        (11, 3.5), (12, 6.1), (13, 13.5), (14, 14.9),
    ),
    branches=(
        (1, 2, 0.01938, 0.05917, 0.0, 0.0, 120.0, 138.0, 150.0),
        (1, 5, 0.05403, 0.22304, 0.0, 0.0, 85.0, 98.0, 110.0),
        (2, 3, 0.04699, 0.19797, 0.0, 0.0, 85.0, 98.0, 110.0),
        (2, 4, 0.05811, 0.17632, 0.0, 0.0, 85.0, 98.0, 110.0),
        (2, 5, 0.05695, 0.17388, 0.0, 0.0, 85.0, 98.0, 110.0),
        (3, 4, 0.06701, 0.17103, 0.0, 0.0, 85.0, 98.0, 110.0),
        (4, 5, 0.01335, 0.04211, 0.0, 0.0, 85.0, 98.0, 110.0),
        (4, 7, 0.0, 0.20912, 0.978, 0.0, 65.0, 75.0, 85.0),
        (4, 9, 0.0, 0.55618, 0.969, 0.0, 65.0, 75.0, 85.0),
        (5, 6, 0.0, 0.25202, 0.932, 0.0, 65.0, 75.0, 85.0),
        (6, 11, 0.09498, 0.1989, 0.0, 0.0, 50.0, 58.0, 65.0),
        (6, 12, 0.12291, 0.25581, 0.0, 0.0, 50.0, 58.0, 65.0),
        (6, 13, 0.06615, 0.13027, 0.0, 0.0, 50.0, 58.0, 65.0),
        (7, 8, 0.0, 0.17615, 0.0, 0.0, 65.0, 75.0, 85.0),
        (7, 9, 0.0, 0.11001, 0.0, 0.0, 65.0, 75.0, 85.0),
        (9, 10, 0.03181, 0.0845, 0.0, 0.0, 50.0, 58.0, 65.0),
        (9, 14, 0.12711, 0.27038, 0.0, 0.0, 50.0, 58.0, 65.0),
        (10, 11, 0.08205, 0.19207, 0.0, 0.0, 50.0, 58.0, 65.0),
        (12, 13, 0.22092, 0.19988, 0.0, 0.0, 50.0, 58.0, 65.0),
        (13, 14, 0.17093, 0.34802, 0.0, 0.0, 50.0, 58.0, 65.0),
    ),
    generators=(
        (1, "NG_CC", 0.0, 332.4, 20.0),
        (2, "COAL", 0.0, 140.0, 28.5),
        (3, "NG_CT", 0.0, 100.0, 38.0),
        (6, "NG_CT", 0.0, 100.0, 41.0),
        (8, "DFO", 0.0, 100.0, 44.5),
    ),
)

IEEE30 = PowerGridSpec(
    name="IEEE 30-bus",
    base_mva=100.0,
    slack_bus_id=1,
    buses=(
        (1, 0.0), (2, 21.7), (3, 2.4), (4, 7.6), (5, 0.0), (6, 0.0),
        (7, 22.8), (8, 30.0), (9, 0.0), (10, 5.8), (11, 0.0), (12, 11.2),
        (13, 0.0), (14, 6.2), (15, 8.2), (16, 3.5), (17, 9.0), (18, 3.2),
        (19, 9.5), (20, 2.2), (21, 17.5), (22, 0.0), (23, 3.2), (24, 8.7),
        (25, 0.0), (26, 3.5), (27, 0.0), (28, 0.0), (29, 2.4), (30, 10.6),
    ),
    branches=(
        (1, 2, 0.02, 0.06, 0.0, 0.0, 130.0, 130.0, 130.0),
        (1, 3, 0.05, 0.19, 0.0, 0.0, 130.0, 130.0, 130.0),
        (2, 4, 0.06, 0.17, 0.0, 0.0, 65.0, 65.0, 65.0),
        (3, 4, 0.01, 0.04, 0.0, 0.0, 130.0, 130.0, 130.0),
        (2, 5, 0.05, 0.2, 0.0, 0.0, 130.0, 130.0, 130.0),
        (2, 6, 0.06, 0.18, 0.0, 0.0, 65.0, 65.0, 65.0),
        (4, 6, 0.01, 0.04, 0.0, 0.0, 90.0, 90.0, 90.0),
        (5, 7, 0.05, 0.12, 0.0, 0.0, 70.0, 70.0, 70.0),
        (6, 7, 0.03, 0.08, 0.0, 0.0, 130.0, 130.0, 130.0),
        (6, 8, 0.01, 0.04, 0.0, 0.0, 32.0, 32.0, 32.0),
        (6, 9, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0),
        (6, 10, 0.0, 0.56, 0.0, 0.0, 32.0, 32.0, 32.0),
        (9, 11, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0),
        (9, 10, 0.0, 0.11, 0.0, 0.0, 65.0, 65.0, 65.0),
        (4, 12, 0.0, 0.26, 0.0, 0.0, 65.0, 65.0, 65.0),
        (12, 13, 0.0, 0.14, 0.0, 0.0, 65.0, 65.0, 65.0),
        (12, 14, 0.12, 0.26, 0.0, 0.0, 32.0, 32.0, 32.0),
        (12, 15, 0.07, 0.13, 0.0, 0.0, 32.0, 32.0, 32.0),
        (12, 16, 0.09, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0),
        (14, 15, 0.22, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0),
        (16, 17, 0.08, 0.19, 0.0, 0.0, 16.0, 16.0, 16.0),
        (15, 18, 0.11, 0.22, 0.0, 0.0, 16.0, 16.0, 16.0),
        (18, 19, 0.06, 0.13, 0.0, 0.0, 16.0, 16.0, 16.0),
        (19, 20, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0),
        (10, 20, 0.09, 0.21, 0.0, 0.0, 32.0, 32.0, 32.0),
        (10, 17, 0.03, 0.08, 0.0, 0.0, 32.0, 32.0, 32.0),
        (10, 21, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0),
        (10, 22, 0.07, 0.15, 0.0, 0.0, 32.0, 32.0, 32.0),
        (21, 22, 0.01, 0.02, 0.0, 0.0, 32.0, 32.0, 32.0),
        (15, 23, 0.1, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0),
        (22, 24, 0.12, 0.18, 0.0, 0.0, 16.0, 16.0, 16.0),
        (23, 24, 0.13, 0.27, 0.0, 0.0, 16.0, 16.0, 16.0),
        (24, 25, 0.19, 0.33, 0.0, 0.0, 16.0, 16.0, 16.0),
        (25, 26, 0.25, 0.38, 0.0, 0.0, 16.0, 16.0, 16.0),
        (25, 27, 0.11, 0.21, 0.0, 0.0, 16.0, 16.0, 16.0),
        (28, 27, 0.0, 0.4, 0.0, 0.0, 65.0, 65.0, 65.0),
        (27, 29, 0.22, 0.42, 0.0, 0.0, 16.0, 16.0, 16.0),
        (27, 30, 0.32, 0.6, 0.0, 0.0, 16.0, 16.0, 16.0),
        (29, 30, 0.24, 0.45, 0.0, 0.0, 16.0, 16.0, 16.0),
        (8, 28, 0.06, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0),
        (6, 28, 0.02, 0.06, 0.0, 0.0, 32.0, 32.0, 32.0),
    ),
    generators=(
        (1, "NG_CC", 0.0, 80.0, 36.0),
        (2, "COAL", 0.0, 80.0, 31.5),
        (22, "NG_CT", 0.0, 50.0, 41.25),
        (27, "NG_CC", 0.0, 55.0, 37.087),
        (23, "NG_CT", 0.0, 30.0, 37.5),
        (13, "DFO", 0.0, 40.0, 40.0),
    ),
)

IEEE118 = PowerGridSpec(
    name="IEEE 118-bus",
    base_mva=100.0,
    slack_bus_id=69,
    buses=(
        (1, 51.0), (2, 20.0), (3, 39.0), (4, 39.0), (5, 0.0), (6, 52.0),
        (7, 19.0), (8, 28.0), (9, 0.0), (10, 0.0), (11, 70.0), (12, 47.0),
        (13, 34.0), (14, 14.0), (15, 90.0), (16, 25.0), (17, 11.0), (18, 60.0),
        (19, 45.0), (20, 18.0), (21, 14.0), (22, 10.0), (23, 7.0), (24, 13.0),
        (25, 0.0), (26, 0.0), (27, 71.0), (28, 17.0), (29, 24.0), (30, 0.0),
        (31, 43.0), (32, 59.0), (33, 23.0), (34, 59.0), (35, 33.0), (36, 31.0),
        (37, 0.0), (38, 0.0), (39, 27.0), (40, 66.0), (41, 37.0), (42, 96.0),
        (43, 18.0), (44, 16.0), (45, 53.0), (46, 28.0), (47, 34.0), (48, 20.0),
        (49, 87.0), (50, 17.0), (51, 17.0), (52, 18.0), (53, 23.0), (54, 113.0),
        (55, 63.0), (56, 84.0), (57, 12.0), (58, 12.0), (59, 277.0), (60, 78.0),
        (61, 0.0), (62, 77.0), (63, 0.0), (64, 0.0), (65, 0.0), (66, 39.0),
        (67, 28.0), (68, 0.0), (69, 0.0), (70, 66.0), (71, 0.0), (72, 12.0),
        (73, 6.0), (74, 68.0), (75, 47.0), (76, 68.0), (77, 61.0), (78, 71.0),
        (79, 39.0), (80, 130.0), (81, 0.0), (82, 54.0), (83, 20.0), (84, 11.0),
        (85, 24.0), (86, 21.0), (87, 0.0), (88, 48.0), (89, 0.0), (90, 163.0),
        (91, 10.0), (92, 65.0), (93, 12.0), (94, 30.0), (95, 42.0), (96, 38.0),
        (97, 15.0), (98, 34.0), (99, 42.0), (100, 37.0), (101, 22.0), (102, 5.0),
        (103, 23.0), (104, 38.0), (105, 31.0), (106, 43.0), (107, 50.0), (108, 2.0),
        (109, 8.0), (110, 39.0), (111, 0.0), (112, 68.0), (113, 6.0), (114, 8.0),
        (115, 22.0), (116, 184.0), (117, 20.0), (118, 33.0),
    ),
    branches=(
        (1, 2, 0.0303, 0.0999, 0.0, 0.0, 200.0, 230.0, 260.0),
        (1, 3, 0.0129, 0.0424, 0.0, 0.0, 200.0, 230.0, 260.0),
        (4, 5, 0.00176, 0.00798, 0.0, 0.0, 200.0, 230.0, 260.0),
        (3, 5, 0.0241, 0.108, 0.0, 0.0, 200.0, 230.0, 260.0),
        (5, 6, 0.0119, 0.054, 0.0, 0.0, 200.0, 230.0, 260.0),
        (6, 7, 0.00459, 0.0208, 0.0, 0.0, 200.0, 230.0, 260.0),
        (8, 9, 0.00244, 0.0305, 0.0, 0.0, 500.0, 550.0, 600.0),
        (8, 5, 0.0, 0.0267, 0.985, 0.0, 360.0, 415.0, 450.0),
        (9, 10, 0.00258, 0.0322, 0.0, 0.0, 500.0, 550.0, 600.0),
        (4, 11, 0.0209, 0.0688, 0.0, 0.0, 200.0, 230.0, 260.0),
        (5, 11, 0.0203, 0.0682, 0.0, 0.0, 200.0, 230.0, 260.0),
        (11, 12, 0.00595, 0.0196, 0.0, 0.0, 200.0, 230.0, 260.0),
        (2, 12, 0.0187, 0.0616, 0.0, 0.0, 200.0, 230.0, 260.0),
        (3, 12, 0.0484, 0.16, 0.0, 0.0, 200.0, 230.0, 260.0),
        (7, 12, 0.00862, 0.034, 0.0, 0.0, 200.0, 230.0, 260.0),
        (11, 13, 0.02225, 0.0731, 0.0, 0.0, 200.0, 230.0, 260.0),
        (12, 14, 0.0215, 0.0707, 0.0, 0.0, 200.0, 230.0, 260.0),
        (13, 15, 0.0744, 0.2444, 0.0, 0.0, 200.0, 230.0, 260.0),
        (14, 15, 0.0595, 0.195, 0.0, 0.0, 200.0, 230.0, 260.0),
        (12, 16, 0.0212, 0.0834, 0.0, 0.0, 200.0, 230.0, 260.0),
        (15, 17, 0.0132, 0.0437, 0.0, 0.0, 200.0, 230.0, 260.0),
        (16, 17, 0.0454, 0.1801, 0.0, 0.0, 200.0, 230.0, 260.0),
        (17, 18, 0.0123, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0),
        (18, 19, 0.01119, 0.0493, 0.0, 0.0, 200.0, 230.0, 260.0),
        (19, 20, 0.0252, 0.117, 0.0, 0.0, 200.0, 230.0, 260.0),
        (15, 19, 0.012, 0.0394, 0.0, 0.0, 200.0, 230.0, 260.0),
        (20, 21, 0.0183, 0.0849, 0.0, 0.0, 200.0, 230.0, 260.0),
        (21, 22, 0.0209, 0.097, 0.0, 0.0, 200.0, 230.0, 260.0),
        (22, 23, 0.0342, 0.159, 0.0, 0.0, 200.0, 230.0, 260.0),
        (23, 24, 0.0135, 0.0492, 0.0, 0.0, 200.0, 230.0, 260.0),
        (23, 25, 0.0156, 0.08, 0.0, 0.0, 200.0, 230.0, 260.0),
        (26, 25, 0.0, 0.0382, 0.96, 0.0, 360.0, 415.0, 450.0),
        (25, 27, 0.0318, 0.163, 0.0, 0.0, 200.0, 230.0, 260.0),
        (27, 28, 0.01913, 0.0855, 0.0, 0.0, 200.0, 230.0, 260.0),
        (28, 29, 0.0237, 0.0943, 0.0, 0.0, 200.0, 230.0, 260.0),
        (30, 17, 0.0, 0.0388, 0.96, 0.0, 360.0, 415.0, 450.0),
        (8, 30, 0.00431, 0.0504, 0.0, 0.0, 360.0, 415.0, 450.0),
        (26, 30, 0.00799, 0.086, 0.0, 0.0, 360.0, 415.0, 450.0),
        (17, 31, 0.0474, 0.1563, 0.0, 0.0, 200.0, 230.0, 260.0),
        (29, 31, 0.0108, 0.0331, 0.0, 0.0, 200.0, 230.0, 260.0),
        (23, 32, 0.0317, 0.1153, 0.0, 0.0, 200.0, 230.0, 260.0),
        (31, 32, 0.0298, 0.0985, 0.0, 0.0, 200.0, 230.0, 260.0),
        (27, 32, 0.0229, 0.0755, 0.0, 0.0, 200.0, 230.0, 260.0),
        (15, 33, 0.038, 0.1244, 0.0, 0.0, 200.0, 230.0, 260.0),
        (19, 34, 0.0752, 0.247, 0.0, 0.0, 200.0, 230.0, 260.0),
        (35, 36, 0.00224, 0.0102, 0.0, 0.0, 200.0, 230.0, 260.0),
        (35, 37, 0.011, 0.0497, 0.0, 0.0, 200.0, 230.0, 260.0),
        (33, 37, 0.0415, 0.142, 0.0, 0.0, 200.0, 230.0, 260.0),
        (34, 36, 0.00871, 0.0268, 0.0, 0.0, 200.0, 230.0, 260.0),
        (34, 37, 0.00256, 0.0094, 0.0, 0.0, 200.0, 230.0, 260.0),
        (38, 37, 0.0, 0.0375, 0.935, 0.0, 360.0, 415.0, 450.0),
        (37, 39, 0.0321, 0.106, 0.0, 0.0, 200.0, 230.0, 260.0),
        (37, 40, 0.0593, 0.168, 0.0, 0.0, 200.0, 230.0, 260.0),
        (30, 38, 0.00464, 0.054, 0.0, 0.0, 360.0, 415.0, 450.0),
        (39, 40, 0.0184, 0.0605, 0.0, 0.0, 200.0, 230.0, 260.0),
        (40, 41, 0.0145, 0.0487, 0.0, 0.0, 200.0, 230.0, 260.0),
        (40, 42, 0.0555, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0),
        (41, 42, 0.041, 0.135, 0.0, 0.0, 200.0, 230.0, 260.0),
        (43, 44, 0.0608, 0.2454, 0.0, 0.0, 200.0, 230.0, 260.0),
        (34, 43, 0.0413, 0.1681, 0.0, 0.0, 200.0, 230.0, 260.0),
        (44, 45, 0.0224, 0.0901, 0.0, 0.0, 200.0, 230.0, 260.0),
        (45, 46, 0.04, 0.1356, 0.0, 0.0, 200.0, 230.0, 260.0),
        (46, 47, 0.038, 0.127, 0.0, 0.0, 200.0, 230.0, 260.0),
        (46, 48, 0.0601, 0.189, 0.0, 0.0, 200.0, 230.0, 260.0),
        (47, 49, 0.0191, 0.0625, 0.0, 0.0, 200.0, 230.0, 260.0),
        (42, 49, 0.0715, 0.323, 0.0, 0.0, 200.0, 230.0, 260.0),
        (42, 49, 0.0715, 0.323, 0.0, 0.0, 200.0, 230.0, 260.0),
        (45, 49, 0.0684, 0.186, 0.0, 0.0, 200.0, 230.0, 260.0),
        (48, 49, 0.0179, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0),
        (49, 50, 0.0267, 0.0752, 0.0, 0.0, 200.0, 230.0, 260.0),
        (49, 51, 0.0486, 0.137, 0.0, 0.0, 200.0, 230.0, 260.0),
        (51, 52, 0.0203, 0.0588, 0.0, 0.0, 200.0, 230.0, 260.0),
        (52, 53, 0.0405, 0.1635, 0.0, 0.0, 200.0, 230.0, 260.0),
        (53, 54, 0.0263, 0.122, 0.0, 0.0, 200.0, 230.0, 260.0),
        (49, 54, 0.073, 0.289, 0.0, 0.0, 200.0, 230.0, 260.0),
        (49, 54, 0.0869, 0.291, 0.0, 0.0, 200.0, 230.0, 260.0),
        (54, 55, 0.0169, 0.0707, 0.0, 0.0, 200.0, 230.0, 260.0),
        (54, 56, 0.00275, 0.00955, 0.0, 0.0, 200.0, 230.0, 260.0),
        (55, 56, 0.00488, 0.0151, 0.0, 0.0, 200.0, 230.0, 260.0),
        (56, 57, 0.0343, 0.0966, 0.0, 0.0, 200.0, 230.0, 260.0),
        (50, 57, 0.0474, 0.134, 0.0, 0.0, 200.0, 230.0, 260.0),
        (56, 58, 0.0343, 0.0966, 0.0, 0.0, 200.0, 230.0, 260.0),
        (51, 58, 0.0255, 0.0719, 0.0, 0.0, 200.0, 230.0, 260.0),
        (54, 59, 0.0503, 0.2293, 0.0, 0.0, 200.0, 230.0, 260.0),
        (56, 59, 0.0825, 0.251, 0.0, 0.0, 200.0, 230.0, 260.0),
        (56, 59, 0.0803, 0.239, 0.0, 0.0, 200.0, 230.0, 260.0),
        (55, 59, 0.04739, 0.2158, 0.0, 0.0, 200.0, 230.0, 260.0),
        (59, 60, 0.0317, 0.145, 0.0, 0.0, 200.0, 230.0, 260.0),
        (59, 61, 0.0328, 0.15, 0.0, 0.0, 200.0, 230.0, 260.0),
        (60, 61, 0.00264, 0.0135, 0.0, 0.0, 200.0, 230.0, 260.0),
        (60, 62, 0.0123, 0.0561, 0.0, 0.0, 200.0, 230.0, 260.0),
        (61, 62, 0.00824, 0.0376, 0.0, 0.0, 200.0, 230.0, 260.0),
        (63, 59, 0.0, 0.0386, 0.96, 0.0, 360.0, 415.0, 450.0),
        (63, 64, 0.00172, 0.02, 0.0, 0.0, 360.0, 415.0, 450.0),
        (64, 61, 0.0, 0.0268, 0.985, 0.0, 360.0, 415.0, 450.0),
        (38, 65, 0.00901, 0.0986, 0.0, 0.0, 360.0, 415.0, 450.0),
        (64, 65, 0.00269, 0.0302, 0.0, 0.0, 360.0, 415.0, 450.0),
        (49, 66, 0.018, 0.0919, 0.0, 0.0, 200.0, 230.0, 260.0),
        (49, 66, 0.018, 0.0919, 0.0, 0.0, 200.0, 230.0, 260.0),
        (62, 66, 0.0482, 0.218, 0.0, 0.0, 200.0, 230.0, 260.0),
        (62, 67, 0.0258, 0.117, 0.0, 0.0, 200.0, 230.0, 260.0),
        (65, 66, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0),
        (66, 67, 0.0224, 0.1015, 0.0, 0.0, 200.0, 230.0, 260.0),
        (65, 68, 0.00138, 0.016, 0.0, 0.0, 360.0, 415.0, 450.0),
        (47, 69, 0.0844, 0.2778, 0.0, 0.0, 200.0, 230.0, 260.0),
        (49, 69, 0.0985, 0.324, 0.0, 0.0, 200.0, 230.0, 260.0),
        (68, 69, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0),
        (69, 70, 0.03, 0.127, 0.0, 0.0, 200.0, 230.0, 260.0),
        (24, 70, 0.00221, 0.4115, 0.0, 0.0, 200.0, 230.0, 260.0),
        (70, 71, 0.00882, 0.0355, 0.0, 0.0, 200.0, 230.0, 260.0),
        (24, 72, 0.0488, 0.196, 0.0, 0.0, 200.0, 230.0, 260.0),
        (71, 72, 0.0446, 0.18, 0.0, 0.0, 200.0, 230.0, 260.0),
        (71, 73, 0.00866, 0.0454, 0.0, 0.0, 200.0, 230.0, 260.0),
        (70, 74, 0.0401, 0.1323, 0.0, 0.0, 200.0, 230.0, 260.0),
        (70, 75, 0.0428, 0.141, 0.0, 0.0, 200.0, 230.0, 260.0),
        (69, 75, 0.0405, 0.122, 0.0, 0.0, 200.0, 230.0, 260.0),
        (74, 75, 0.0123, 0.0406, 0.0, 0.0, 200.0, 230.0, 260.0),
        (76, 77, 0.0444, 0.148, 0.0, 0.0, 200.0, 230.0, 260.0),
        (69, 77, 0.0309, 0.101, 0.0, 0.0, 200.0, 230.0, 260.0),
        (75, 77, 0.0601, 0.1999, 0.0, 0.0, 200.0, 230.0, 260.0),
        (77, 78, 0.00376, 0.0124, 0.0, 0.0, 200.0, 230.0, 260.0),
        (78, 79, 0.00546, 0.0244, 0.0, 0.0, 200.0, 230.0, 260.0),
        (77, 80, 0.017, 0.0485, 0.0, 0.0, 200.0, 230.0, 260.0),
        (77, 80, 0.0294, 0.105, 0.0, 0.0, 200.0, 230.0, 260.0),
        (79, 80, 0.0156, 0.0704, 0.0, 0.0, 200.0, 230.0, 260.0),
        (68, 81, 0.00175, 0.0202, 0.0, 0.0, 360.0, 415.0, 450.0),
        (81, 80, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0),
        (77, 82, 0.0298, 0.0853, 0.0, 0.0, 200.0, 230.0, 260.0),
        (82, 83, 0.0112, 0.03665, 0.0, 0.0, 200.0, 230.0, 260.0),
        (83, 84, 0.0625, 0.132, 0.0, 0.0, 200.0, 230.0, 260.0),
        (83, 85, 0.043, 0.148, 0.0, 0.0, 200.0, 230.0, 260.0),
        (84, 85, 0.0302, 0.0641, 0.0, 0.0, 200.0, 230.0, 260.0),
        (85, 86, 0.035, 0.123, 0.0, 0.0, 200.0, 230.0, 260.0),
        (86, 87, 0.02828, 0.2074, 1.0, 0.0, 200.0, 230.0, 260.0),
        (85, 88, 0.02, 0.102, 0.0, 0.0, 200.0, 230.0, 260.0),
        (85, 89, 0.0239, 0.173, 0.0, 0.0, 200.0, 230.0, 260.0),
        (88, 89, 0.0139, 0.0712, 0.0, 0.0, 200.0, 230.0, 260.0),
        (89, 90, 0.0518, 0.188, 0.0, 0.0, 200.0, 230.0, 260.0),
        (89, 90, 0.0238, 0.0997, 0.0, 0.0, 200.0, 230.0, 260.0),
        (90, 91, 0.0254, 0.0836, 0.0, 0.0, 200.0, 230.0, 260.0),
        (89, 92, 0.0099, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0),
        (89, 92, 0.0393, 0.1581, 0.0, 0.0, 200.0, 230.0, 260.0),
        (91, 92, 0.0387, 0.1272, 0.0, 0.0, 200.0, 230.0, 260.0),
        (92, 93, 0.0258, 0.0848, 0.0, 0.0, 200.0, 230.0, 260.0),
        (92, 94, 0.0481, 0.158, 0.0, 0.0, 200.0, 230.0, 260.0),
        (93, 94, 0.0223, 0.0732, 0.0, 0.0, 200.0, 230.0, 260.0),
        (94, 95, 0.0132, 0.0434, 0.0, 0.0, 200.0, 230.0, 260.0),
        (80, 96, 0.0356, 0.182, 0.0, 0.0, 200.0, 230.0, 260.0),
        (82, 96, 0.0162, 0.053, 0.0, 0.0, 200.0, 230.0, 260.0),
        (94, 96, 0.0269, 0.0869, 0.0, 0.0, 200.0, 230.0, 260.0),
        (80, 97, 0.0183, 0.0934, 0.0, 0.0, 200.0, 230.0, 260.0),
        (80, 98, 0.0238, 0.108, 0.0, 0.0, 200.0, 230.0, 260.0),
        (80, 99, 0.0454, 0.206, 0.0, 0.0, 200.0, 230.0, 260.0),
        (92, 100, 0.0648, 0.295, 0.0, 0.0, 200.0, 230.0, 260.0),
        (94, 100, 0.0178, 0.058, 0.0, 0.0, 200.0, 230.0, 260.0),
        (95, 96, 0.0171, 0.0547, 0.0, 0.0, 200.0, 230.0, 260.0),
        (96, 97, 0.0173, 0.0885, 0.0, 0.0, 200.0, 230.0, 260.0),
        (98, 100, 0.0397, 0.179, 0.0, 0.0, 200.0, 230.0, 260.0),
        (99, 100, 0.018, 0.0813, 0.0, 0.0, 200.0, 230.0, 260.0),
        (100, 101, 0.0277, 0.1262, 0.0, 0.0, 200.0, 230.0, 260.0),
        (92, 102, 0.0123, 0.0559, 0.0, 0.0, 200.0, 230.0, 260.0),
        (101, 102, 0.0246, 0.112, 0.0, 0.0, 200.0, 230.0, 260.0),
        (100, 103, 0.016, 0.0525, 0.0, 0.0, 200.0, 230.0, 260.0),
        (100, 104, 0.0451, 0.204, 0.0, 0.0, 200.0, 230.0, 260.0),
        (103, 104, 0.0466, 0.1584, 0.0, 0.0, 200.0, 230.0, 260.0),
        (103, 105, 0.0535, 0.1625, 0.0, 0.0, 200.0, 230.0, 260.0),
        (100, 106, 0.0605, 0.229, 0.0, 0.0, 200.0, 230.0, 260.0),
        (104, 105, 0.00994, 0.0378, 0.0, 0.0, 200.0, 230.0, 260.0),
        (105, 106, 0.014, 0.0547, 0.0, 0.0, 200.0, 230.0, 260.0),
        (105, 107, 0.053, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0),
        (105, 108, 0.0261, 0.0703, 0.0, 0.0, 200.0, 230.0, 260.0),
        (106, 107, 0.053, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0),
        (108, 109, 0.0105, 0.0288, 0.0, 0.0, 200.0, 230.0, 260.0),
        (103, 110, 0.03906, 0.1813, 0.0, 0.0, 200.0, 230.0, 260.0),
        (109, 110, 0.0278, 0.0762, 0.0, 0.0, 200.0, 230.0, 260.0),
        (110, 111, 0.022, 0.0755, 0.0, 0.0, 200.0, 230.0, 260.0),
        (110, 112, 0.0247, 0.064, 0.0, 0.0, 200.0, 230.0, 260.0),
        (17, 113, 0.00913, 0.0301, 0.0, 0.0, 200.0, 230.0, 260.0),
        (32, 113, 0.0615, 0.203, 0.0, 0.0, 200.0, 230.0, 260.0),
        (32, 114, 0.0135, 0.0612, 0.0, 0.0, 200.0, 230.0, 260.0),
        (27, 115, 0.0164, 0.0741, 0.0, 0.0, 200.0, 230.0, 260.0),
        (114, 115, 0.0023, 0.0104, 0.0, 0.0, 200.0, 230.0, 260.0),
        (68, 116, 0.00034, 0.00405, 1.0, 0.0, 360.0, 415.0, 450.0),
        (12, 117, 0.0329, 0.14, 0.0, 0.0, 200.0, 230.0, 260.0),
        (75, 118, 0.0145, 0.0481, 0.0, 0.0, 200.0, 230.0, 260.0),
        (76, 118, 0.0164, 0.0544, 0.0, 0.0, 200.0, 230.0, 260.0),
    ),
    generators=(
        (1, "WND", 0.0, 100.0, 40.35),
        (4, "NG_CT", 0.0, 100.0, 40.38),
        (6, "NG_CT", 0.0, 100.0, 40.41),
        (8, "NG_CT", 0.0, 100.0, 40.44),
        (10, "COAL", 0.0, 550.0, 24.3978),
        (12, "NG_CT", 0.0, 185.0, 27.7676),
        (15, "NG_CT", 0.0, 100.0, 40.53),
        (18, "WND", 0.0, 100.0, 40.56),
        (19, "NG_CT", 0.0, 100.0, 40.59),
        (24, "NG_CT", 0.0, 100.0, 40.62),
        (25, "NG_CC", 0.0, 320.0, 25.3909),
        (26, "NG_CC", 0.0, 414.0, 24.9446),
        (27, "NG_CT", 0.0, 100.0, 40.71),
        (31, "NG_CT", 0.0, 107.0, 73.89),
        (32, "WND", 0.0, 100.0, 40.77),
        (34, "NG_CT", 0.0, 100.0, 40.8),
        (36, "NG_CT", 0.0, 100.0, 40.83),
        (40, "NG_CT", 0.0, 100.0, 40.86),
        (42, "NG_CT", 0.0, 100.0, 40.89),
        (46, "NG_CT", 0.0, 119.0, 42.4911),
        (49, "NG_CC", 0.0, 304.0, 25.8157),
        (54, "WND", 0.0, 148.0, 31.4217),
        (55, "SUN", 0.0, 100.0, 41.01),
        (56, "NG_CT", 0.0, 100.0, 41.04),
        (59, "NG_CC", 0.0, 255.0, 26.4781),
        (61, "NG_CC", 0.0, 260.0, 26.4375),
        (62, "NG_CT", 0.0, 100.0, 41.13),
        (65, "COAL", 0.0, 491.0, 25.2051),
        (66, "COAL", 0.0, 492.0, 25.2329),
        (69, "COAL", 0.0, 805.2, 26.3274),
        (70, "NG_CT", 0.0, 100.0, 41.25),
        (72, "NG_CT", 0.0, 100.0, 41.28),
        (73, "NG_CT", 0.0, 100.0, 41.31),
        (74, "SUN", 0.0, 100.0, 41.34),
        (76, "NG_CT", 0.0, 100.0, 41.37),
        (77, "WND", 0.0, 100.0, 41.4),
        (80, "COAL", 0.0, 577.0, 25.3138),
        (85, "NG_CT", 0.0, 100.0, 41.46),
        (87, "NG_CT", 0.0, 104.0, 112.14),
        (89, "COAL", 0.0, 707.0, 25.2466),
        (90, "NG_CT", 0.0, 100.0, 41.55),
        (91, "NG_CT", 0.0, 100.0, 41.58),
        (92, "WND", 0.0, 100.0, 41.61),
        (99, "NG_CT", 0.0, 100.0, 41.64),
        (100, "NG_CC", 0.0, 352.0, 26.2089),
        (103, "NG_CT", 0.0, 140.0, 33.6),
        (104, "NG_CT", 0.0, 100.0, 41.73),
        (105, "NG_CT", 0.0, 100.0, 41.76),
        (107, "NG_CT", 0.0, 100.0, 41.79),
        (110, "WND", 0.0, 100.0, 41.82),
        (111, "NG_CT", 0.0, 136.0, 34.7222),
        (112, "NG_CT", 0.0, 100.0, 41.88),
        (113, "NG_CT", 0.0, 100.0, 41.91),
        (116, "NG_CT", 0.0, 100.0, 41.94),
    ),
)


def tarjan_multigraph_bridges(num_buses: int, endpoints: np.ndarray) -> np.ndarray:
    """Iterative Tarjan bridge-finding treating parallel circuits as non-bridges."""
    num_branches = len(endpoints)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_buses)]
    for ell, (u, v) in enumerate(endpoints):
        ui, vi = int(u), int(v)
        adj[ui].append((vi, ell))
        adj[vi].append((ui, ell))

    disc = [-1] * num_buses
    low = [0] * num_buses
    is_bridge = np.zeros(num_branches, dtype=bool)
    timer = 0

    for root in range(num_buses):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        # stack frames: (u, parent_edge, next_neighbor_idx)
        stack: list[tuple[int, int, int]] = [(root, -1, 0)]
        while stack:
            u, parent_edge, idx = stack[-1]
            if idx < len(adj[u]):
                v, edge_id = adj[u][idx]
                stack[-1] = (u, parent_edge, idx + 1)
                if edge_id == parent_edge:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, edge_id, 0))
                elif disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    pu, _, _ = stack[-1]
                    low[pu] = min(low[pu], low[u])
                    if low[u] > disc[pu]:
                        is_bridge[parent_edge] = True
    return is_bridge


def build_grid_model(grid: PowerGridSpec) -> dict[str, Any]:
    """Assemble sparse B_bus, reduced B', exact PTDF, and exact N-1 LODF."""
    n = len(grid.buses)
    l = len(grid.branches)
    g = len(grid.generators)
    bus_map = {bid: idx for idx, (bid, _) in enumerate(grid.buses)}
    slack_idx = bus_map[grid.slack_bus_id]
    non_slack = np.array([i for i in range(n) if i != slack_idx], dtype=np.int64)

    from_idx = np.array([bus_map[br[0]] for br in grid.branches], dtype=np.int64)
    to_idx = np.array([bus_map[br[1]] for br in grid.branches], dtype=np.int64)
    x_pu = np.array([br[3] for br in grid.branches], dtype=np.float64)
    tap = np.array([br[4] if br[4] != 0.0 else 1.0 for br in grid.branches], dtype=np.float64)
    shift_rad = np.deg2rad(np.array([br[5] for br in grid.branches], dtype=np.float64))
    b_mw = grid.base_mva / (tap * x_pu)

    rate_a = np.array(
        [br[6] if (br[6] > 0.0 and np.isfinite(br[6])) else np.inf for br in grid.branches],
        dtype=np.float64,
    )
    rate_emerg = np.array(
        [
            next((r for r in (br[8], br[7], br[6]) if r > 0.0 and np.isfinite(r)), np.inf)
            for br in grid.branches
        ],
        dtype=np.float64,
    )

    rows = np.concatenate([np.arange(l), np.arange(l)])
    cols = np.concatenate([from_idx, to_idx])
    vals = np.concatenate([np.ones(l), -np.ones(l)])
    A = sp.csc_matrix((vals, (rows, cols)), shape=(l, n))
    Db = sp.diags(b_mw, format="csc")
    B_f = (Db @ A).tocsc()
    B_bus = (A.T @ B_f).tocsc()

    f_shift = -b_mw * shift_rad
    p_shift = np.asarray(A.T @ f_shift).ravel()

    B_red = B_bus[non_slack, :][:, non_slack].tocsc()
    lu = spla.splu(B_red)

    # Solve B' * H_red^T = B_f[:, non_slack]^T via sparse LU
    rhs = B_f[:, non_slack].T.toarray()
    H_red_T = lu.solve(rhs)
    H = np.zeros((l, n), dtype=np.float64)
    H[:, non_slack] = H_red_T.T

    # Compute relative linear solve residual
    res_mat = B_red @ H_red_T - rhs
    b_norm = float(spla.norm(B_red, ord=np.inf))
    h_norm = float(np.linalg.norm(H_red_T, ord=np.inf))
    rhs_norm = float(np.linalg.norm(rhs, ord=np.inf))
    ptdf_max_res = float(np.max(np.abs(res_mat)) / max(b_norm * h_norm + rhs_norm, 1.0))

    # Vectorized N-1 LODF matrix with Tarjan multigraph bridge check
    endpoints = np.column_stack([from_idx, to_idx])
    tarjan_bridge = tarjan_multigraph_bridges(n, endpoints)
    dH = H[:, from_idx] - H[:, to_idx]  # shape (L, L)
    denom = 1.0 - np.diag(dH)
    is_islanding = tarjan_bridge | (np.abs(denom) <= 1e-9)

    LODF = np.zeros((l, l), dtype=np.float64)
    non_isl_mask = ~is_islanding
    LODF[:, non_isl_mask] = dH[:, non_isl_mask] / denom[None, non_isl_mask]
    np.fill_diagonal(LODF, -1.0)

    # Verify PTDF/LODF against direct single-branch-removal solves
    pd_base = np.array([b[1] for b in grid.buses], dtype=np.float64)
    p_inj = -pd_base.copy()
    p_inj[slack_idx] += float(pd_base.sum())
    rhs_pf = (p_inj - p_shift)[non_slack]
    theta = np.zeros(n, dtype=np.float64)
    theta[non_slack] = lu.solve(rhs_pf)
    f_direct = B_f @ theta + f_shift
    f_ptdf = H @ (p_inj - p_shift) + f_shift
    ptdf_vs_direct_err = float(np.max(np.abs(f_ptdf - f_direct)))

    gen_bus_idx = np.array([bus_map[gen[0]] for gen in grid.generators], dtype=np.int64)
    C_g = np.zeros((n, g), dtype=np.float64)
    for gi, bi in enumerate(gen_bus_idx):
        C_g[bi, gi] = 1.0
    p_min = np.array([gen[2] for gen in grid.generators], dtype=np.float64)
    p_max = np.array([gen[3] for gen in grid.generators], dtype=np.float64)
    mc = np.array([gen[4] for gen in grid.generators], dtype=np.float64)
    fuels = [gen[1] for gen in grid.generators]

    # Sample direct outage check for LODF
    non_isl_idx = np.where(non_isl_mask)[0]
    step = max(1, len(non_isl_idx) // 12) if len(non_isl_idx) > 41 else 1
    lodf_vs_direct_err = 0.0
    for k in non_isl_idx[::step]:
        f_post_lodf = f_ptdf + LODF[:, k] * f_ptdf[k]
        keep = np.arange(l) != k
        A_k = A[keep, :]
        B_fk = (sp.diags(b_mw[keep], format="csc") @ A_k).tocsc()
        B_busk = (A_k.T @ B_fk).tocsc()
        B_redk = B_busk[non_slack, :][:, non_slack].tocsc()
        p_shift_k = np.asarray(A_k.T @ f_shift[keep]).ravel()
        th_k = np.zeros(n, dtype=np.float64)
        th_k[non_slack] = spla.spsolve(B_redk, (p_inj - p_shift_k)[non_slack])
        f_dir_k = B_fk @ th_k + f_shift[keep]
        lodf_vs_direct_err = max(
            lodf_vs_direct_err,
            abs(float(f_post_lodf[k])),
            float(np.max(np.abs(f_post_lodf[keep] - f_dir_k))),
        )

    return {
        "name": grid.name,
        "n": n,
        "l": l,
        "g": g,
        "slack_idx": slack_idx,
        "bus_map": bus_map,
        "pd_base": pd_base,
        "rate_a": rate_a,
        "rate_emerg": rate_emerg,
        "H": H,
        "H_g": H @ C_g,
        "f_shift": f_shift,
        "p_shift": p_shift,
        "LODF": LODF,
        "is_islanding": is_islanding,
        "gen_bus_idx": gen_bus_idx,
        "C_g": C_g,
        "p_min": p_min,
        "p_max": p_max,
        "mc": mc,
        "fuels": fuels,
        "ptdf_max_res": ptdf_max_res,
        "ptdf_vs_direct_err": ptdf_vs_direct_err,
        "lodf_vs_direct_err": lodf_vs_direct_err,
    }


def solve_dcopf_highs(
    model: dict[str, Any],
    demand_mw: np.ndarray | None = None,
    gen_avail: np.ndarray | None = None,
    n1: bool = False,
    viol_tol: float = 1e-7,
    max_rounds: int = 50,
    include_vectors: bool = True,
) -> dict[str, Any]:
    """Solve single-period base or N-1 SC-DCOPF via HiGHS with lazy contingency cuts."""
    n, l, g = model["n"], model["l"], model["g"]
    H, H_g = model["H"], model["H_g"]
    f_shift, p_shift = model["f_shift"], model["p_shift"]
    LODF, is_islanding = model["LODF"], model["is_islanding"]
    rate_a, rate_emerg = model["rate_a"], model["rate_emerg"]
    pd_vec = model["pd_base"] if demand_mw is None else demand_mw
    avail = np.ones(g, dtype=np.float64) if gen_avail is None else gen_avail
    p_max_eff = model["p_max"] * avail
    p_min_eff = np.minimum(model["p_min"], p_max_eff)
    bounds = list(zip(p_min_eff.tolist(), p_max_eff.tolist()))
    c = model["mc"]
    A_eq = np.ones((1, g), dtype=np.float64)
    b_eq = np.array([float(pd_vec.sum())], dtype=np.float64)
    rhs_shift = pd_vec + p_shift

    # Active cut lists: each entry is (monitored_branch, contingency_branch_or_None, direction +1/-1)
    # Using lazy cutting-plane generation matches full 2*L^2 SC-DCOPF identically.
    active_cuts: list[tuple[int, int | None, int]] = []
    cut_set: set[tuple[int, int | None, int]] = set()
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []

    non_isl = np.where(~is_islanding)[0]
    lim_base = np.isfinite(rate_a)
    lim_emerg = np.isfinite(rate_emerg)
    opts = {
        "primal_feasibility_tolerance": 1e-9,
        "dual_feasibility_tolerance": 1e-9,
        "mip_rel_gap": 0.0,
    }

    res = None
    pg = np.zeros(g, dtype=np.float64)
    flows = np.zeros(l, dtype=np.float64)
    cut_rounds = 0
    total_iters = 0

    for round_idx in range(1, max_rounds + 1):
        cut_rounds = round_idx
        A_ub = np.vstack(ub_rows) if ub_rows else None
        b_ub = np.array(ub_rhs, dtype=np.float64) if ub_rhs else None
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=opts)
        if not res.success:
            raise RuntimeError(f"HiGHS DC-OPF failed on {model['name']} (round {round_idx}): {res.message}")
        total_iters += int(getattr(res, "nit", 0) or 0)
        pg = res.x
        p_inj = model["C_g"] @ pg - pd_vec
        flows = H @ (p_inj - p_shift) + f_shift

        new_cuts: list[tuple[float, int, int | None, int]] = []
        # Screen base-case thermal limits
        for ell in np.where(lim_base)[0]:
            f_val = flows[ell]
            lim = rate_a[ell]
            if f_val > lim + viol_tol and (int(ell), None, 1) not in cut_set:
                new_cuts.append((f_val - lim, int(ell), None, 1))
            elif -f_val > lim + viol_tol and (int(ell), None, -1) not in cut_set:
                new_cuts.append((-f_val - lim, int(ell), None, -1))

        # Screen all non-islanding N-1 contingencies vectorized
        if n1 and len(non_isl) > 0:
            # F_post[ell, idx] = flows[ell] + LODF[ell, k] * flows[k]
            F_post = flows[:, None] + LODF[:, non_isl] * flows[non_isl][None, :]
            for pos, k_val in enumerate(non_isl):
                F_post[k_val, pos] = 0.0
            abs_post = np.abs(F_post)
            over = abs_post - rate_emerg[:, None]
            over[~lim_emerg, :] = -np.inf
            mon_idx, k_pos = np.where(over > viol_tol)
            for mi, kp in zip(mon_idx, k_pos):
                k_val = int(non_isl[kp])
                ell = int(mi)
                fv = F_post[ell, kp]
                direction = 1 if fv > 0.0 else -1
                if (ell, k_val, direction) not in cut_set:
                    new_cuts.append((float(over[ell, kp]), ell, k_val, direction))

        if not new_cuts:
            break

        # Cap additions per round only when huge to keep LP compact and deterministic
        new_cuts.sort(key=lambda item: (-item[0], item[1], -1 if item[2] is None else item[2], item[3]))
        for _, ell, k_val, direction in new_cuts[:40]:
            cut_set.add((ell, k_val, direction))
            active_cuts.append((ell, k_val, direction))
            if k_val is None:
                row = H_g[ell]
                f_sh = f_shift[ell]
                lim = rate_a[ell]
                h_full = H[ell]
            else:
                lk = LODF[ell, k_val]
                row = H_g[ell] + lk * H_g[k_val]
                f_sh = f_shift[ell] + lk * f_shift[k_val]
                lim = rate_emerg[ell]
                h_full = H[ell] + lk * H[k_val]
            rhs_offset = float(h_full @ rhs_shift) - f_sh
            if direction == 1:
                ub_rows.append(row)
                ub_rhs.append(lim + rhs_offset)
            else:
                ub_rows.append(-row)
                ub_rhs.append(lim - rhs_offset)

    assert res is not None
    total_cost = float(res.fun)
    lambda_sys = float(res.eqlin.marginals[0])
    cong_slack = np.zeros(n, dtype=np.float64)
    ms_shadow = 0.0
    binding_count = 0
    is_congested = False

    if active_cuts:
        ineq_marg = res.ineqlin.marginals
        for idx, (ell, k_val, direction) in enumerate(active_cuts):
            # SciPy linprog marginal for A_ub x <= b_ub is d(obj)/d(b_ub) <= 0
            mu = float(-ineq_marg[idx])
            if mu > 1e-9:
                is_congested = True
            if mu <= 1e-12:
                continue
            binding_count += 1
            if k_val is None:
                o_row = H[ell]
                f_val = float(flows[ell])
                f_sh = float(f_shift[ell])
            else:
                lk = float(LODF[ell, k_val])
                o_row = H[ell] + lk * H[k_val]
                f_val = float(flows[ell] + lk * flows[k_val])
                f_sh = float(f_shift[ell] + lk * f_shift[k_val])
            signed_mu = mu if direction == 1 else -mu
            cong_slack -= signed_mu * o_row
            f_eff = f_val - f_sh + float(o_row @ p_shift)
            ms_shadow += signed_mu * f_eff

    lossless_lmp = lambda_sys + cong_slack
    energy_price = float(lossless_lmp[model["slack_idx"]])
    congestion = lossless_lmp - energy_price

    pos_pd = np.maximum(pd_vec, 0.0)
    tot_pd = float(pos_pd.sum())
    lw_lmp = float((lossless_lmp @ pos_pd) / tot_pd) if tot_pd > 0.0 else float(lossless_lmp.mean())
    load_payment = float(lossless_lmp @ pd_vec)
    gen_revenue = float(lossless_lmp[model["gen_bus_idx"]] @ pg)
    cong_rent = load_payment - gen_revenue
    ms_err = abs(cong_rent - ms_shadow)
    pb_err = abs(float(pg.sum()) - float(pd_vec.sum()))
    base_viol = float(np.max(np.maximum(0.0, np.abs(flows[lim_base]) - rate_a[lim_base]))) if lim_base.any() else 0.0
    n1_viol = 0.0
    if n1 and len(non_isl) > 0 and lim_emerg.any():
        F_post = flows[:, None] + LODF[:, non_isl] * flows[non_isl][None, :]
        for pos, k_val in enumerate(non_isl):
            F_post[k_val, pos] = 0.0
        n1_viol = float(np.max(np.maximum(0.0, np.abs(F_post[lim_emerg, :]) - rate_emerg[lim_emerg, None])))

    out: dict[str, Any] = {
        "total_cost": total_cost,
        "system_energy_price": energy_price,
        "load_weighted_lmp": lw_lmp,
        "min_lmp": float(lossless_lmp.min()),
        "max_lmp": float(lossless_lmp.max()),
        "total_load_payment": load_payment,
        "total_generator_revenue": gen_revenue,
        "producer_surplus": gen_revenue - total_cost,
        "congestion_rent": cong_rent,
        "merchandising_surplus_shadow": ms_shadow,
        "merchandising_surplus_error": ms_err,
        "power_balance_error_mw": pb_err,
        "max_base_flow_violation_mw": base_viol,
        "max_n1_flow_violation_mw": n1_viol,
        "binding_constraints_count": binding_count,
        "is_congested": is_congested,
        "cut_rounds": cut_rounds,
        "lp_iterations": total_iters,
    }
    if include_vectors:
        out["dispatch_mw"] = pg.tolist()
        out["branch_flows_mw"] = flows.tolist()
        out["nodal_lmps"] = lossless_lmp.tolist()
        out["nodal_congestion"] = congestion.tolist()
    return out


def estimate_ols_inference_py(
    X: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    hac_max_lag: int = 24,
) -> dict[str, Any]:
    """OLS with analytic, HC1, Newey-West Bartlett HAC, and CR1 cluster-robust SEs."""
    n, k = X.shape
    dof = n - k
    Q, R = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ y)
    y_hat = X @ beta
    resid = y - y_hat
    rss = float(np.sum(resid * resid))
    y_centered = y - float(np.mean(y))
    tss = float(np.sum(y_centered * y_centered))
    sigma2 = rss / dof

    xtx_inv = np.linalg.inv(X.T @ X)
    se_analytic = np.sqrt(np.maximum(0.0, sigma2 * np.diag(xtx_inv)))

    hc1_scale = n / dof
    Xe = X * resid[:, None]
    meat_hc = hc1_scale * (Xe.T @ Xe)
    v_hc1 = xtx_inv @ meat_hc @ xtx_inv
    se_hc1 = np.sqrt(np.maximum(0.0, np.diag(v_hc1)))

    # Newey-West Bartlett HAC with n/(n-k) finite-sample factor (matching dispatch.rs)
    max_lag = min(hac_max_lag, n - 1)
    meat_hac = meat_hc.copy()
    for lag in range(1, max_lag + 1):
        w = hc1_scale * (1.0 - lag / (max_lag + 1.0))
        G = Xe[lag:].T @ Xe[:-lag]
        meat_hac += w * (G + G.T)
    v_hac = xtx_inv @ meat_hac @ xtx_inv
    se_hac = np.sqrt(np.maximum(0.0, np.diag(v_hac)))

    se_cr1 = None
    num_clusters = None
    v_active = v_hc1
    se_active = se_hc1
    t_dof = float(dof)

    if cluster_ids is not None:
        uniq, inv_idx = np.unique(cluster_ids, return_inverse=True)
        g_cl = len(uniq)
        if g_cl >= 2:
            num_clusters = int(g_cl)
            scores = np.zeros((g_cl, k), dtype=np.float64)
            np.add.at(scores, inv_idx, Xe)
            cr1_scale = (g_cl / (g_cl - 1.0)) * ((n - 1.0) / dof)
            meat_cl = cr1_scale * (scores.T @ scores)
            v_cl = xtx_inv @ meat_cl @ xtx_inv
            se_cr1 = np.sqrt(np.maximum(0.0, np.diag(v_cl)))
            v_active = v_cl
            se_active = se_cr1
            t_dof = float(g_cl - 1)

    t_stats = np.where(se_active > 0.0, beta / np.where(se_active > 0.0, se_active, 1.0), 0.0)
    p_vals = np.where(se_active > 0.0, 2.0 * t_dist.sf(np.abs(t_stats), t_dof), 1.0)

    r2 = float(np.clip(1.0 - rss / tss, 0.0, 1.0)) if tss > 0.0 else 1.0
    adj_r2 = float(1.0 - ((n - 1.0) / dof) * (1.0 - r2)) if tss > 0.0 else 1.0

    slope_start = 1 if k > 1 else 0
    q_slopes = k - slope_start
    f_stat = float(((tss - rss) / q_slopes) / sigma2) if (tss > rss and sigma2 > 0.0 and q_slopes > 0) else 0.0
    f_pval = float(f_dist.sf(f_stat, q_slopes, dof))

    sub_b = beta[slope_start:]
    sub_v = v_active[slope_start:, slope_start:]
    try:
        wald_stat = float(max(0.0, sub_b @ np.linalg.solve(sub_v, sub_b)))
    except np.linalg.LinAlgError:
        wald_stat = 0.0
    wald_pval = float(chi2.sf(wald_stat, q_slopes))

    out: dict[str, Any] = {
        "num_obs": int(n),
        "num_params": int(k),
        "residual_dof": int(dof),
        "coefficients": beta.tolist(),
        "se_analytic": se_analytic.tolist(),
        "se_hc1_sandwich": se_hc1.tolist(),
        "se_newey_west_hac": se_hac.tolist(),
        "t_stats": t_stats.tolist(),
        "p_values": p_vals.tolist(),
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "f_stat": f_stat,
        "f_p_value": f_pval,
        "wald_chi2_stat": wald_stat,
        "wald_chi2_p_value": wald_pval,
    }
    if se_cr1 is not None and num_clusters is not None:
        out["se_cluster_cr1"] = se_cr1.tolist()
        out["num_clusters"] = num_clusters
    return out


def infer_grid_from_df(df: pd.DataFrame) -> PowerGridSpec:
    bus_cols = [c for c in df.columns if c.strip().lower().startswith(("bus_", "pd_"))]
    if len(bus_cols) == 30:
        return IEEE30
    if len(bus_cols) == 118:
        return IEEE118
    return IEEE14


def run_hourly_csv(csv_path: Path, n1: bool = False) -> dict[str, Any]:
    """Read HourlyLoadProfile CSV matching dcopf-cli schema and run HiGHS dispatch."""
    t0 = time.perf_counter()
    df = pd.read_csv(csv_path)
    grid = infer_grid_from_df(df)
    model = build_grid_model(grid)

    cols_ci = {c.strip().lower(): c for c in df.columns}
    bus_cols = [c for c in df.columns if c.strip().lower().startswith(("bus_", "pd_"))]
    n, g = model["n"], model["g"]
    base_pd = model["pd_base"]
    base_tot = float(base_pd.sum())
    h_count = len(df)

    if len(bus_cols) == n:
        pd_mat = df[bus_cols].to_numpy(dtype=np.float64)
    elif any(k in cols_ci for k in ("load_scale", "demand_scale", "load_mult", "multiplier")):
        key = next(k for k in ("load_scale", "demand_scale", "load_mult", "multiplier") if k in cols_ci)
        mult = df[cols_ci[key]].to_numpy(dtype=np.float64)
        pd_mat = mult[:, None] * base_pd[None, :]
    elif any(k in cols_ci for k in ("total_load_mw", "system_load_mw", "load_mw", "demand_mw")):
        key = next(k for k in ("total_load_mw", "system_load_mw", "load_mw", "demand_mw") if k in cols_ci)
        tot = df[cols_ci[key]].to_numpy(dtype=np.float64)
        mult = tot / base_tot if base_tot > 0.0 else np.ones(h_count)
        pd_mat = mult[:, None] * base_pd[None, :]
    else:
        pd_mat = np.broadcast_to(base_pd, (h_count, n)).copy()

    solar_key = next((k for k in ("solar_cf", "pv_cf", "solar_avail") if k in cols_ci), None)
    wind_key = next((k for k in ("wind_cf", "wind_avail") if k in cols_ci), None)
    solar_cf = np.clip(df[cols_ci[solar_key]].to_numpy(dtype=np.float64), 0.0, 1.0) if solar_key else np.ones(h_count)
    wind_cf = np.clip(df[cols_ci[wind_key]].to_numpy(dtype=np.float64), 0.0, 1.0) if wind_key else np.ones(h_count)

    is_solar = np.array([any(tok in ft.upper() for tok in ("SUN", "SOLAR", "PV")) for ft in model["fuels"]])
    is_wind = np.array([any(tok in ft.upper() for tok in ("WND", "WIND")) for ft in model["fuels"]])
    avail_mat = np.ones((h_count, g), dtype=np.float64)
    if is_solar.any():
        avail_mat[:, is_solar] = solar_cf[:, None]
    if is_wind.any():
        avail_mat[:, is_wind] = wind_cf[:, None]

    H, H_g = model["H"], model["H_g"]
    rate_a = model["rate_a"]
    lim_mask = np.isfinite(rate_a)
    H_lim = H[lim_mask, :]
    H_g_lim = H_g[lim_mask, :]
    f_sh_lim = model["f_shift"][lim_mask]
    p_shift = model["p_shift"]
    gen_bus_idx = model["gen_bus_idx"]
    p_min = model["p_min"]
    p_max = model["p_max"]
    c = model["mc"]
    A_eq = np.ones((1, g), dtype=np.float64)

    hourly_cost = np.zeros(h_count, dtype=np.float64)
    hourly_load_pay = np.zeros(h_count, dtype=np.float64)
    hourly_cong_rent = np.zeros(h_count, dtype=np.float64)
    hourly_energy_served = pd_mat.sum(axis=1)
    hourly_sys_lmp = np.zeros(h_count, dtype=np.float64)
    congested_hours = 0

    if not n1:
        # Precompute vectorized RHS offsets across all hours once.
        A_ub = np.vstack([H_g_lim, -H_g_lim])
        h_pd_shift = (pd_mat + p_shift[None, :]) @ H_lim.T - f_sh_lim[None, :]
        rhs_pos = rate_a[lim_mask][None, :] + h_pd_shift
        rhs_neg = rate_a[lim_mask][None, :] - h_pd_shift
        b_ub_all = np.hstack([rhs_pos, rhs_neg])
        n_lim = H_lim.shape[0]
        opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}

        for t in range(h_count):
            p_max_eff = p_max * avail_mat[t]
            p_min_eff = np.minimum(p_min, p_max_eff)
            res = linprog(
                c,
                A_ub=A_ub,
                b_ub=b_ub_all[t],
                A_eq=A_eq,
                b_eq=[float(hourly_energy_served[t])],
                bounds=list(zip(p_min_eff.tolist(), p_max_eff.tolist())),
                method="highs",
                options=opts,
            )
            if not res.success:
                raise RuntimeError(f"HiGHS failed at hour {t}: {res.message}")
            pg = res.x
            cost = float(res.fun)
            lam_sys = float(res.eqlin.marginals[0])
            ineq_m = res.ineqlin.marginals
            mu_pos = -ineq_m[:n_lim]
            mu_neg = -ineq_m[n_lim:]
            mu_abs = mu_pos + mu_neg
            if float(mu_abs.max()) > 1e-9:
                congested_hours += 1
            cong = -(H_lim.T @ (mu_pos - mu_neg))
            lmp = lam_sys + cong

            pd_t = pd_mat[t]
            pos_pd = np.maximum(pd_t, 0.0)
            tot_pos = float(pos_pd.sum())
            lw_lmp = float((lmp @ pos_pd) / tot_pos) if tot_pos > 0.0 else float(lmp.mean())
            load_pay = float(lmp @ pd_t)
            gen_rev = float(lmp[gen_bus_idx] @ pg)
            hourly_cost[t] = cost
            hourly_load_pay[t] = load_pay
            hourly_cong_rent[t] = load_pay - gen_rev
            hourly_sys_lmp[t] = lw_lmp
    else:
        for t in range(h_count):
            sol = solve_dcopf_highs(model, demand_mw=pd_mat[t], gen_avail=avail_mat[t], n1=True, include_vectors=False)
            hourly_cost[t] = sol["total_cost"]
            hourly_load_pay[t] = sol["total_load_payment"]
            hourly_cong_rent[t] = sol["congestion_rent"]
            hourly_sys_lmp[t] = sol["load_weighted_lmp"]
            if sol["is_congested"]:
                congested_hours += 1

    # Reliability-weighted unbiased mean & SD (matching WeightedStats in linalg.rs)
    pos_w = hourly_energy_served
    w_mask = pos_w > 0.0
    w_vec = pos_w[w_mask]
    x_vec = hourly_sys_lmp[w_mask]
    w1 = float(np.sum(w_vec))
    w2 = float(np.sum(w_vec * w_vec))
    lw_mean = float(np.sum(w_vec * x_vec) / w1) if w1 > 0.0 else float(np.mean(hourly_sys_lmp))
    denom = w1 - (w2 / w1) if w1 > 0.0 else 0.0
    lw_std = float(np.sqrt(max(0.0, np.sum(w_vec * (x_vec - lw_mean) ** 2) / denom))) if (len(w_vec) >= 2 and denom > 0.0) else 0.0

    ols = None
    if h_count >= 3:
        X = np.column_stack([np.ones(h_count), hourly_energy_served])
        clusters = (np.arange(h_count) // 24) if (h_count // 24) >= 2 else None
        ols = estimate_ols_inference_py(X, hourly_sys_lmp, cluster_ids=clusters, hac_max_lag=24)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out: dict[str, Any] = {
        "mode": "hourly_profile_dispatch",
        "input": str(csv_path),
        "grid": grid.name,
        "hours": int(h_count),
        "total_production_cost": float(np.sum(hourly_cost)),
        "total_load_payment": float(np.sum(hourly_load_pay)),
        "total_congestion_rent": float(np.sum(hourly_cong_rent)),
        "total_energy_served_mwh": float(np.sum(hourly_energy_served)),
        "congested_hours": int(congested_hours),
        "load_weighted_lmp_mean": lw_mean,
        "load_weighted_lmp_std": lw_std,
        "lmp_min": float(np.min(hourly_sys_lmp)),
        "lmp_p50": float(np.quantile(hourly_sys_lmp, 0.50, method="linear")),
        "lmp_max": float(np.max(hourly_sys_lmp)),
        "elapsed_ms": elapsed_ms,
    }
    if ols is not None:
        out["price_load_ols"] = ols
    return out


# ---------------- Real EIA Form 860 / Form 923 Calibration ----------------

def _clean_num_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.strip().str.replace(",", "", regex=False).replace(
            {".": np.nan, "": np.nan, "nan": np.nan, "NM": np.nan, "nm": np.nan, "NA": np.nan, "N/A": np.nan}
        ),
        errors="coerce",
    )


def _is_zero_fuel(fuel: str) -> bool:
    return fuel in {"SUN", "WND", "WAT", "MWH", "GEO"}


def _eia_marginal_cost(fuel: str, pm: str, hr: float) -> float:
    if _is_zero_fuel(fuel):
        return 0.0
    if fuel == "NUC":
        return 8.50
    if fuel in {"NG", "OG", "BFG"}:
        vom = 2.50 if pm in {"CA", "CC", "CS", "CT"} else 5.00
        return hr * 3.50 + vom
    if fuel in {"BIT", "RC", "WC", "ANT"}:
        return hr * 2.50 + 4.50
    if fuel in {"SUB", "LIG", "SGC"}:
        return hr * 2.10 + 4.50
    if fuel in {"DFO", "RFO", "KER", "JF", "PC", "WO", "PET"}:
        return hr * 16.50 + 5.00
    if fuel in {"LFG", "OBG", "WDS", "AB", "BLQ", "MSW", "OBS", "SLW", "WDL"}:
        return hr * 2.00 + 4.50
    return hr * 3.50 + 5.00


def calibrate_eia_and_solve(eia860_path: Path, eia923_path: Path, grid: PowerGridSpec) -> dict[str, Any]:
    """Independent pandas + SciPy calibration of real EIA-860/923 fleet onto standard grid."""
    with open(eia860_path, "r", encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    skip = 0 if "Plant Code" in first_line else 1
    g860 = pd.read_csv(eia860_path, skiprows=skip, dtype=str, keep_default_na=False)
    g860.columns = [" ".join(c.split()) for c in g860.columns]

    g923 = pd.read_csv(eia923_path, dtype=str, keep_default_na=False)
    g923.columns = [" ".join(c.split()) for c in g923.columns]

    # Parse EIA-923 plant-level and plant-pm-fuel empirical heat rates
    p923_id = _clean_num_series(g923["Plant Id"]).round()
    p923_pm = g923["Reported Prime Mover"].str.strip().str.upper()
    p923_fuel = g923["Reported Fuel Type Code"].str.strip().str.upper()
    p923_mmbtu = _clean_num_series(g923["Elec Fuel Consumption MMBtu"]).fillna(0.0)
    p923_mwh = _clean_num_series(g923["Net Generation (Megawatthours)"]).fillna(0.0)

    valid_thermal = (
        p923_id.notna()
        & (~p923_fuel.map(_is_zero_fuel))
        & (p923_mwh > 100.0)
        & (p923_mmbtu > 0.0)
    )
    hr_raw = np.where(valid_thermal, p923_mmbtu / np.where(p923_mwh > 0, p923_mwh, 1.0), np.nan)
    valid_hr = valid_thermal & (hr_raw >= 3.0) & (hr_raw <= 25.0)
    df923 = pd.DataFrame({
        "plant_id": p923_id[valid_hr].astype(np.int64),
        "pm": p923_pm[valid_hr],
        "fuel": p923_fuel[valid_hr],
        "mmbtu": p923_mmbtu[valid_hr],
        "mwh": p923_mwh[valid_hr],
        "hr": hr_raw[valid_hr],
    })
    exact_grp = df923.groupby(["plant_id", "pm", "fuel"], as_index=False)[["mmbtu", "mwh"]].sum()
    exact_hr = {
        (int(r.plant_id), r.pm, r.fuel): float(r.mmbtu / r.mwh)
        for r in exact_grp.itertuples(index=False)
        if 3.0 <= r.mmbtu / r.mwh <= 25.0
    }
    pf_grp = df923.groupby(["plant_id", "fuel"], as_index=False)[["mmbtu", "mwh"]].sum()
    pf_hr = {
        (int(r.plant_id), r.fuel): float(r.mmbtu / r.mwh)
        for r in pf_grp.itertuples(index=False)
        if 3.0 <= r.mmbtu / r.mwh <= 25.0
    }
    fuel_med_hr = df923.groupby("fuel")["hr"].median().to_dict()

    # Join EIA-860 units
    p860_code = _clean_num_series(g860["Plant Code"]).round()
    p860_gid = g860["Generator ID"].str.strip()
    p860_pm = g860["Prime Mover"].str.strip().str.upper()
    p860_fuel = g860["Energy Source 1"].str.strip().str.upper()
    p860_np = _clean_num_series(g860["Nameplate Capacity (MW)"]).fillna(0.0)
    p860_sum = _clean_num_series(g860["Summer Capacity (MW)"])
    p860_cap = p860_sum.fillna(p860_np)

    units: list[tuple[float, int, str, str, str, float]] = []
    for pc, gid, pm, fuel, cap in zip(p860_code, p860_gid, p860_pm, p860_fuel, p860_cap):
        if pd.isna(pc) or cap <= 0.0:
            continue
        pci = int(pc)
        if _is_zero_fuel(fuel) or fuel == "NUC":
            hr = 0.0
        elif (pci, pm, fuel) in exact_hr:
            hr = exact_hr[(pci, pm, fuel)]
        elif (pci, fuel) in pf_hr:
            hr = pf_hr[(pci, fuel)]
        elif fuel in fuel_med_hr:
            hr = float(fuel_med_hr[fuel])
        else:
            continue
        mc = _eia_marginal_cost(fuel, pm, hr)
        units.append((mc, pci, gid, fuel, pm, float(cap)))

    units.sort(key=lambda u: (u[0], u[1], u[2]))
    caps = np.array([u[5] for u in units], dtype=np.float64)
    mcs = np.array([u[0] for u in units], dtype=np.float64)
    total_cap = float(caps.sum())
    weighted_mean_mc = float(np.sum(caps * mcs) / total_cap) if total_cap > 0.0 else 0.0

    # Capacity-quantile merit-order calibration matching apply_eia_calibration
    g_count = len(grid.generators)
    ranked = sorted(range(g_count), key=lambda idx: (grid.generators[idx][4], idx + 1))
    cum_cap = np.cumsum(caps)
    new_gens = list(grid.generators)
    for rank_pos, gen_idx in enumerate(ranked):
        q = (rank_pos + 0.5) / g_count
        target = q * max(total_cap, 1.0)
        eia_idx = int(np.searchsorted(cum_cap, target, side="left"))
        eia_idx = min(eia_idx, len(units) - 1)
        chosen = units[eia_idx]
        is_vre = chosen[3] in {"SUN", "WND"}
        allow_vre = g_count >= 12 and rank_pos < (g_count // 4)
        if is_vre and not allow_vre:
            found = next((u for u in units[eia_idx:] if u[3] not in {"SUN", "WND"}), None)
            if found is None:
                found = next((u for u in reversed(units[:eia_idx]) if u[3] not in {"SUN", "WND"}), chosen)
            chosen = found
        old = new_gens[gen_idx]
        new_gens[gen_idx] = (old[0], chosen[3], old[2], old[3], chosen[0] + 1e-4 * rank_pos)

    cal_grid = PowerGridSpec(
        name=f"{grid.name} (EIA-860/923 Calibrated)",
        base_mva=grid.base_mva,
        buses=grid.buses,
        slack_bus_id=grid.slack_bus_id,
        branches=grid.branches,
        generators=tuple(new_gens),
    )
    model = build_grid_model(cal_grid)
    include_vec = model["n"] <= 30
    return {
        "grid": cal_grid.name,
        "calibrated_units": len(units),
        "total_capacity_mw": total_cap,
        "weighted_mean_mc": weighted_mean_mc,
        "base_dcopf": solve_dcopf_highs(model, n1=False, include_vectors=include_vec),
        "n1_sc_dcopf": solve_dcopf_highs(model, n1=True, include_vectors=include_vec),
    }


def summarize_standard_grid(grid: PowerGridSpec) -> dict[str, Any]:
    model = build_grid_model(grid)
    base_sol = solve_dcopf_highs(model, n1=False, include_vectors=True)
    n1_sol = solve_dcopf_highs(model, n1=True, include_vectors=True)
    return {
        "grid": grid.name,
        "num_buses": model["n"],
        "num_branches": model["l"],
        "slack_index": model["slack_idx"],
        "islanding_branches": int(model["is_islanding"].sum()),
        "is_islanding": model["is_islanding"].tolist(),
        "ptdf_max_solve_residual": model["ptdf_max_res"],
        "ptdf_vs_direct_flow_max_err": model["ptdf_vs_direct_err"],
        "lodf_vs_direct_outage_max_err": model["lodf_vs_direct_err"],
        "ptdf_matrix": model["H"].tolist(),
        "lodf_matrix": model["LODF"].tolist(),
        "base_dcopf": base_sol,
        "n1_sc_dcopf": n1_sol,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Python SciPy/HiGHS DC-OPF oracle & benchmark")
    parser.add_argument("--parity-csv", type=Path, default=Path("benchmarks/data/parity.csv"))
    parser.add_argument("--scale-csv", type=Path, default=Path("benchmarks/data/scale.csv"))
    parser.add_argument("--runs", type=int, default=3, help="Warm benchmark runs for scale.csv")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/python_results.json"))
    parser.add_argument("--skip-eia", action="store_true")
    args = parser.parse_args()

    t_total = time.perf_counter()
    results: dict[str, Any] = {
        "engine": "python_scipy_highs",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    # 1. Exact IEEE 14 & IEEE 30 PTDF/LODF/DC-OPF/N-1 SC-DCOPF reference
    t0 = time.perf_counter()
    results["ieee14"] = summarize_standard_grid(IEEE14)
    results["ieee30"] = summarize_standard_grid(IEEE30)
    results["standard_grids_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. Parity CSV (single run)
    if args.parity_csv.exists():
        results["parity"] = run_hourly_csv(args.parity_csv, n1=False)
    else:
        raise FileNotFoundError(f"missing parity CSV: {args.parity_csv}")

    # 3. Scale CSV (median of args.runs runs)
    if args.scale_csv.exists():
        run_times = []
        last_scale = None
        for _ in range(max(1, args.runs)):
            last_scale = run_hourly_csv(args.scale_csv, n1=False)
            run_times.append(last_scale["elapsed_ms"])
        assert last_scale is not None
        last_scale["runs_ms"] = run_times
        last_scale["median_ms"] = float(np.median(run_times))
        last_scale["min_ms"] = float(np.min(run_times))
        last_scale["max_ms"] = float(np.max(run_times))
        results["scale"] = last_scale
        results["scale_ms_median"] = float(last_scale["median_ms"])
    else:
        raise FileNotFoundError(f"missing scale CSV: {args.scale_csv}")

    # 4. Real EIA Form 860 / 923 empirical calibration check
    real_dir = os.environ.get("REAL_DATA_DIR")
    if (not args.skip_eia) and real_dir:
        p860 = Path(real_dir) / "eia_form860_generators_real.csv"
        p923 = Path(real_dir) / "eia_form923_gen_fuel_real.csv"
        if p860.exists() and p923.exists():
            t_eia = time.perf_counter()
            results["eia_real"] = {
                "source_860": str(p860),
                "source_923": str(p923),
                "ieee30": calibrate_eia_and_solve(p860, p923, IEEE30),
                "ieee118": calibrate_eia_and_solve(p860, p923, IEEE118),
                "elapsed_ms": (time.perf_counter() - t_eia) * 1000.0,
            }

    results["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    results["total_elapsed_ms"] = (time.perf_counter() - t_total) * 1000.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "output": str(args.output),
        "parity_ms": round(results["parity"]["elapsed_ms"], 3),
        "parity_cost": results["parity"]["total_production_cost"],
        "parity_congested_hours": results["parity"]["congested_hours"],
        "scale_ms_median": float(results["scale_ms_median"]),
        "scale_median_ms": round(results["scale"]["median_ms"], 3),
        "scale_runs_ms": [round(x, 3) for x in results["scale"]["runs_ms"]],
        "scale_cost": results["scale"]["total_production_cost"],
        "scale_congested_hours": results["scale"]["congested_hours"],
        "peak_rss_mb": round(results["peak_rss_mb"], 2),
        "total_elapsed_ms": round(results["total_elapsed_ms"], 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
