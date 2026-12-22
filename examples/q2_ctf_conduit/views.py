"""Preview renders of q2_ctf_conduit_b1 (Q2PRO preset).
Usage: python3 views.py q2_ctf_conduit_b1.bsp out.png [--preset q2pro --strict-cameras]
"""
import os
import sys

sys.path.insert(0, os.environ.get('QMAP_CORE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'qmap'))
from view_sheet import main as sheet_main, make_sheet  # noqa: E402

CAMS = [
    ('mid conduit atrium: +128 Quad island & grapple trusses', (-352, -192, 112), 28, -4),
    ('blue base flag hall: +128 mezzanine & grand stairs', (1344, -224, 96), 34, -4),
    ('red base flag hall: mirrored crimson identity', (-1344, 224, 96), -146, -4),
    ('north high overpass (+128): MH & grapple lane', (-352, 576, 192), 0, 2),
    ('south low undercroft (-128): barrel vault & BA', (-352, -576, -48), 0, 2),
    ('blue forecourt: baffled mid gate & lane stairs', (640, -224, 80), 32, -4),
]


def main(bsp, out, **options):
    return make_sheet(bsp, out, CAMS, **options)


if __name__ == '__main__':
    sheet_main(CAMS)
