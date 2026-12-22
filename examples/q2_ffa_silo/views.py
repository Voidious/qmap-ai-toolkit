"""Preview renders of q2_ffa_silo_b1 (Q2PRO preset).
Usage: python3 views.py q2_ffa_silo_b1.bsp out.png [--preset q2pro --strict-cameras]
"""
import os
import sys

sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'qmap'))
from view_sheet import main as sheet_main, make_sheet  # noqa: E402

CAMS = [
    ('central silo: Quad cross-bridge & skylight', (-176, -144, 80), 42, -10),
    ('east cargo bay: crates, gabled trusses & catwalk', (432, -304, 80), 62, -6),
    ('SE conduit (-128): barrel vault, lift & tele_pad', (64, -688, -48), 18, 2),
    ('north catwalk link (+128): shard trail & stairs', (-64, 480, 192), 4, 4),
    ('NE control loft (+256): overlooking cargo bay', (688, 624, 328), -122, 16),
    ('silo upper deck (+128): looking across bridge', (0, 224, 192), -90, 8),
]


def main(bsp, out, **options):
    return make_sheet(bsp, out, CAMS, **options)


if __name__ == '__main__':
    sheet_main(CAMS)
