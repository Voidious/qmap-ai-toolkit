# =========================================================================
# q2_ctf_conduit ("Power Conduit") — Mirror-Symmetric Quake 2 ThreeWave CTF
#
# Three visually independent, solid-walled midfield lanes across x = 0 so
# NO single mid vantage cuts all routes (walk OR ThreeWave grapple):
#   1. Center Conduit Atrium (0..448, solid coffered ceiling + overhead trusses
#      so ThreeWave's non-sky 650 u/s grapple sticks cleanly; +128 Quad bridge
#      over Power Shield at 0, flanked by hook perches at +224).
#   2. North High Overpass Lane (+128..384): separated by a 192u solid wall,
#      long high-speed grapple & walk corridor (MH at x=0) joining each base's
#      north +128 flag gallery, with mid-wing stair cross-links down to ground.
#   3. South Low Undercroft (-128..128): separated by a 192u solid wall,
#      barrel-vaulted subterranean lane (BA at x=0) rising into each base via
#      clipped stairs (-128 -> 0) and a 64x64 func_plat lift (-128 -> +128).
# Twin Bases (Blue x > 0 / Red x < 0 via carve_pair & SYM='mirror'):
#   Flag sits on a +128 rear mezzanine with 3 exits: ground stairs to forecourt,
#   north +128 gallery to North Overpass, and south +128 gallery to lift/drop.
# Both ThreeWave spawn sets: 16 info_player_team1/2 + 12 info_player_deathmatch.
# =========================================================================

# 1. Neutral Center Conduit Atrium (x in [-448, 448], y in [-256, 256], 0..448, sym=False)
#    Solid coffered ceiling + trusses (zero SURF_SKY over main swing lane -> crisp Q2 grapple anchors!)
carve((-448, -256, 448, 256), 0, 448, 'mid', sym=False, primary=True)
for _c in ('ne', 'nw', 'se', 'sw'):
    chamfer((-448, -256, 448, 256), _c, 64, 0, 448, sym=False)
# Overhead solid grapple girder trusses across the atrium (z=352..448)
truss((-256, -256, -232, 256), 'y', 352, 448, beam_h=16, knee=32, tex='gold_trim', sym=False)
truss((232, -256, 256, 256), 'y', 352, 448, beam_h=16, knee=32, tex='gold_trim', sym=False)
# Central +128 Quad platform with stairs on north/south & open pass underneath (Power Shield at 0)
fill((-96, -96, 96, 96), 112, 128, 'bridge', sym=False)
fill((-96, -96, -64, -64), 0, 112, 'pillar', sym=False)
fill((64, -96, 96, -64), 0, 112, 'pillar', sym=False)
fill((-96, 64, -64, 96), 0, 112, 'pillar', sym=False)
fill((64, 64, 96, 96), 0, 112, 'pillar', sym=False)
inlay((-64, -64, 64, 64), 128, 'mid_stand', sym=False)
# Twin grapple-accessible side catwalk spurs & steps up to +128 Quad bridge
fill((96, -256, 192, -192), 0, 64, 'ledge', sym=False)
stairs(192, -256, 320, -192, 'x', 0, 64, rev=True, sym=False, clip=True)
stairs(96, -192, 192, -64, 'y', 64, 128, sym=False, clip=True)
fill((-192, 192, -96, 256), 0, 64, 'ledge', sym=False)
stairs(-320, 192, -192, 256, 'x', 0, 64, sym=False, clip=True)
stairs(-192, 64, -96, 192, 'y', 64, 128, rev=True, sym=False, clip=True)
# Hook perches high on the north/south walls (+224)
perch((-64, 224, 64, 256), 224, sym=False)
perch((-64, -256, 64, -224), 224, sym=False)
room_lamps((-448, -256, 448, 256), 448, step=256, value=560, sym=False)
point_light(0, 0, 80, 240, color='255 224 164', sym=False)
point_light(0, 0, 272, 340, color='255 224 164', sym=False)
ambient('drone', 0, 0, 224, sym=False)
label(0, 0, 'MID CONDUIT 0 / +128', 0)

# 2. Neutral North High Overpass Lane (x in [-1152, 1152], y in [448, 704], +128..384, sym=False)
#    Solid 192u wall (y in [256, 448]) isolates North Lane visually from Center Atrium!
carve((-1152, 448, 1152, 704), 128, 384, 'north', sym=False)
# Staggered cover piers breaking full end-to-end railgun sightlines while keeping clean grapple lines
fill((-64, 448, 64, 512), 128, 384, 'pillar', sym=False)
fill((-512, 640, -448, 704), 128, 384, 'pillar', sym=False)
fill((448, 640, 512, 704), 128, 384, 'pillar', sym=False)
inlay((-64, 544, 64, 672), 128, 'mid_stand', sym=False)
room_lamps((-1152, 448, 1152, 704), 384, step=256, value=500, sym=False)
label(0, 592, 'NORTH OVERPASS +128', 128)

# 3. Neutral South Low Undercroft (x in [-1152, 1152], y in [-704, -448], -128..128, sym=False)
#    Solid 192u wall (y in [-448, -256]) isolates South Lane visually from Center Atrium!
carve((-1152, -704, 1152, -448), -128, 128, 'south', sym=False)
barrel_vault((-1152, -704, 1152, -448), 'x', 64, 128, segs=4, sym=False)
fill((-64, -512, 64, -448), -128, 64, 'pillar', sym=False)
fill((-512, -704, -448, -640), -128, 64, 'pillar', sym=False)
fill((448, -704, 512, -640), -128, 64, 'pillar', sym=False)
inlay((-64, -672, 64, -544), -128, 'mid_stand', sym=False)
room_lamps((-1152, -704, 1152, -448), 128, step=256, value=480, sym=False)
ambient('drip', 0, -576, 0, sym=False)
label(0, -592, 'SOUTH UNDERCROFT -128', -128)

# 4. Team Forecourts (Blue x > 0 / Red x < 0 via carve_pair -> TEAM_PAIR auto-swaps themes!)
#    Arched gateway from Mid Conduit -> Forecourt, baffled pier preventing mid_sees_flag!
arch_door((448, -96, 576, 96), 'y', 0, 192, 'mid', arch_h=48, trim=True)
carve_pair((576, -320, 1152, 320), 0, 384, 'blue', 'red')
chamfer((576, -320, 1152, 320), 'nw', 64, 0, 384)
chamfer((576, -320, 1152, 320), 'sw', 64, 0, 384)
# Solid baffle column in center of forecourt blocking direct mid-to-flag LOS
fill((832, -96, 928, 96), 0, 384, 'pillar')
# Cross-link stairs rising north 0 -> +128 from Forecourt up into North Overpass Lane!
carve((704, 320, 832, 448), 0, 384, 'blue')
stairs(704, 192, 832, 448, 'y', 0, 128, clip=True)
# Cross-link stairs dropping south 0 -> -128 from Forecourt down into South Undercroft!
# Foot at y=-576 inside Undercroft (-704..-448), landing cleanly onto Forecourt z=0 at y=-320.
carve((704, -448, 832, -320), -128, 192, 'south')
stairs(704, -576, 832, -320, 'y', -128, 0, clip=True)
room_lamps((576, -320, 1152, 320), 384, step=256, value=540)
label(992, 0, 'FORECOURT 0', 0)

# 5. Twin Team Flag Bases (Blue x in [1152, 1792] / Red x in [-1792, -1152])
#    Wide ground entrance from Forecourt (y in [-192, 192], baffled around central column)
carve((1152, -192, 1280, -64), 0, 192, 'blue', door=True)
carve((1152, 64, 1280, 192), 0, 192, 'blue', door=True)
# Main Flag Chamber (1280..1792, -448..448, 0..384)
carve((1280, -448, 1792, 448), 0, 384, 'blue')
chamfer((1280, -448, 1792, 448), 'ne', 64, 0, 384)
chamfer((1280, -448, 1792, 448), 'se', 64, 0, 384)
# Raised +128 Rear Flag Mezzanine (1600..1792, -448..448) with 64u clear foyer (x=1280..1344) before grand stairs!
fill((1600, -448, 1792, 448), BOT, 128, None)
# Broad central grand stairs rising 0 -> +128 onto the Flag Mezzanine (x=1344..1600, y=-128..128)
stairs(1344, -128, 1600, 128, 'x', 0, 128, clip=True)
strip_ramp((1344, -128, 1600, 128), 48, 176, 112)
# Stacked North & South Base Galleries (+128) over the ground floor (0..112 open underneath)
fill((1280, 256, 1600, 448), 112, 128, 'bridge')
fill((1280, -448, 1600, -256), 112, 128, 'bridge')
# Flag Exit #2 (North): +128 corridor joining Base North Gallery straight into North Overpass Lane!
carve((1152, 448, 1536, 704), 128, 384, 'blue')
chamfer((1152, 448, 1536, 704), 'ne', 64, 128, 384)
# Flag Exit #3 (South): +128 balcony room over South Undercroft with 64x64 func_plat (-128 -> +128)
# AND a clean drop-down opening / tele_pad from South Undercroft (-128 -> +128)!
carve((1152, -704, 1536, -448), -128, 384, 'blue')
chamfer((1152, -704, 1536, -448), 'se', 64, -128, 384)
fill((1280, -704, 1536, -448), 112, 128, 'bridge')
fill((1280, -480, 1312, -448), -128, 112, 'pillar')
# Q2 64x64 func_plat lift rising -128 -> +128 right into the Base South Gallery!
carve((1376, -544, 1440, -480), -144, 384, 'blue', door=True)
plat((1376, -544, 1440, -480), -128, 128, tex='step_tread')
# Team-specific flag stand inlays (written with sym=False so Blue gets blue_stand & Red gets red_stand!)
inlay((1632, -64, 1760, 64), 128, 'blue_stand', sym=False)
inlay((-1760, -64, -1632, 64), 128, 'red_stand', sym=False)
room_lamps((1280, -448, 1792, 448), 384, step=256, value=540)
room_lamps((1152, 448, 1536, 704), 384, step=256, value=480)
room_lamps((1152, -704, 1536, -448), 384, step=256, value=480)
point_light(1408, -576, 16, 260, color='198 224 255', sym=False)
point_light(-1408, -576, 16, 260, color='255 204 192', sym=False)
ambient('machinery', 1664, 0, 224)
label(1664, 0, 'BLUE FLAG +128', 128)

# 6. Q2-native freestanding tele_pad (South Undercroft -128 -> Base North +128 Gallery, sym=True -> 2 pads)
tele_pad(1200, -576, -128, 1408, 576, 128, 180, plinth=0, mat='pad_mat', frame='gold_trim', warp='pad_mat')

# 7. BOTH ThreeWave CTF spawn sets:
#    A) 16 initial team starts (8 Blue team=2 + 8 Red team=1 via SYM='mirror')
player_start(1408, -192, 0, 180)
team_spawn(1408, -192, 0, 180, team=2)
team_spawn(1408, 192, 0, 180, team=2)
team_spawn(1408, -352, 0, 135, team=2)
team_spawn(1408, 352, 0, 225, team=2)
team_spawn(1680, -288, 128, 180, team=2)
team_spawn(1680, 288, 128, 180, team=2)
team_spawn(1408, 352, 128, 180, team=2)
team_spawn(1408, -352, 128, 180, team=2)

#    B) 12 deathmatch respawns (6 x SYM='mirror' across forecourts & all 3 lanes)
spawn(672, -224, 0, 135, 'fc_s')
spawn(672, 224, 0, 225, 'fc_n')
spawn(1056, -240, 0, 180, 'fc_se')
spawn(1056, 240, 0, 180, 'fc_ne')
spawn(896, 576, 128, 180, 'north_lane')
spawn(896, -576, -128, 180, 'south_lane')
