"""Preview renders of q2_duel_turbine_b1 (Q2PRO preset).
Usage: python3 views.py q2_duel_turbine_b1.bsp out.png [--preset q2pro --strict-cameras]
"""
import os
import sys

sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'qmap'))
from view_sheet import main as sheet_main, make_sheet  # noqa: E402

CAMS = [
    ('central turbine atrium & +128 catwalk', (-176, -176, 80), 42, -6),
    ('west boiler bay: gabled trusses & RL', (-624, -128, 72), 48, -4),
    ('coolant sump (-96): MH & teleporter pad', (-608, -384, 16), -45, 14),
    ('east reactor shaft: lift, SE balcony & +256 deck', (432, 288, 144), -72, 6),
    ('upper rail deck (+256): BA & overlook', (624, 592, 328), -122, 16),
    ('NW catwalk gallery (+128): CA & shard run', (-368, 624, 192), -36, 8),
]


def main(bsp, out, **options):
    return make_sheet(bsp, out, CAMS, **options)


if __name__ == '__main__':
    sheet_main(CAMS)
