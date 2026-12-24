# =========================================================================
# q2_ffa_silo ("Storage Silo") — 4-6 Player Quake 2 FFA Example (SYM='rotate')
#
# Rotational four-tier skeleton (-128, 0, +128, +256):
#   Center (sym=False): Octagonal Reactor Silo (0..448) with sky oculus,
#     MH at ground center (0) directly under a +128 N-S Quad cross-bridge.
#   East / West halves (sym=True, 180-deg rotation):
#     0    : Gabled Cargo Bays with crates, RL, SSG, clipped stairs -> +128
#     +128 : Perimeter Catwalks (CA) & N/S Catwalk Links (two 4-shard runs)
#     +256 : Upper Control Lofts overlooking Cargo Bays (RG east / Adren west)
#     -128 : Conduit Undercrofts (BA east / Power Shield west) with stairs to
#            Cargo Bay (0), 64x64 func_plat lift (-128 -> +128), and Q2-native
#            tele_pad (-128 -> +256 Loft).
# =========================================================================

# 1. Central Octagonal Silo (0..448, straddles origin -> sym=False)
carve((-256, -256, 256, 256), 0, 448, 'silo', sym=False, primary=True)
oculus((-128, -128, 128, 128), 448, sym=False)
for _c in ('ne', 'nw', 'se', 'sw'):
    chamfer((-256, -256, 256, 256), _c, 96, 0, 448, sym=False)
# +128 North-South Cross-Bridge over ground floor (0..112 open air underneath!)
fill((-64, -256, 64, 256), 112, 128, 'bridge', sym=False)
inlay((-64, -64, 64, 64), 128, 'stand_top', sym=False)
inlay((-64, -64, 64, 64), 0, 'stand_top', sym=False)
room_lamps((-256, -256, 256, 256), 448, step=256, value=540, sym=False)
point_light(0, 0, 80, 260, color='255 198 164', sym=False)
point_light(0, 0, 272, 320, color='255 212 184', sym=False)
ambient('drone', 0, 0, 192, sym=False)
label(0, -160, 'SILO 0 / BRIDGE +128', 0)

# 2. Twin Cargo Bays (0..384, sym=True -> east + rotated west)
arch_door((256, -64, 384, 64), 'y', 0, 160, 'silo', arch_h=48, trim=True)
carve((384, -384, 768, 384), 0, 384, 'bay')
chamfer((384, -384, 768, 384), 'ne', 64, 0, 320)
chamfer((384, -384, 768, 384), 'se', 64, 0, 320)
gable_ceil((384, -384, 768, 384), 'x', 320, 384)
truss((384, -144, 768, -120), 'x', 320, 384, beam_h=16, knee=24, tex='cop_trim')
truss((384, 120, 768, 144), 'x', 320, 384, beam_h=16, knee=24, tex='cop_trim')
# Stacked +128 north catwalk deck inside Cargo Bay (0..112 clear underneath)
fill((384, 256, 768, 384), 112, 128, 'bridge')
fill((384, 256, 416, 288), 0, 112, 'pillar')
fill((576, 256, 608, 288), 0, 112, 'pillar')
# Clipped stairs rising north 0 -> +128 along east wall of Cargo Bay
stairs(640, 0, 768, 256, 'y', 0, 128, clip=True)
strip_ramp((640, 0, 768, 256), 48, 176, 112)
# Cargo crate cover block breaking bay sightlines (clear of stairs & doorways)
fill((448, -224, 512, -128), 0, 64, 'crate')
room_lamps((384, -384, 768, 384), 384, step=256, value=500)
point_light(496, 320, 80, 210, color='255 216 168')
ambient('machinery', 576, -64, 96)
label(528, 32, 'CARGO BAY 0', 0)

# 3. Twin Catwalk Links (+128..352) & Upper Control Lofts (+256..448, sym=True)
# North bridge arch from Silo +128 -> Catwalk Link (+ rotated south copy)
carve((-64, 256, 64, 384), 128, 288, 'silo', door=True)
carve((-128, 384, 448, 576), 128, 352, 'loft')
# West landing north to y=704 giving full clear foot for the x=128..384 stair up to +256
carve((-128, 576, 128, 704), 128, 352, 'loft')
# Connector from Catwalk Link south onto Cargo Bay +128 catwalk (ends cleanly at x=448 -> no floating lintel)
carve((384, 384, 448, 448), 128, 288, 'loft', door=True)
# Enclosed clipped stair rising east +128 -> +256 up to Upper Control Loft (8 steps = 256u)
carve((128, 576, 384, 704), 128, 448, 'loft')
stairs(128, 576, 384, 704, 'x', 128, 256, clip=True)
strip_ramp((128, 576, 384, 704), 176, 304, 112)
# Upper Control Loft (+256..448) with open drop-down overlook into Cargo Bay!
carve((384, 448, 768, 704), 256, 448, 'loft')
chamfer((384, 448, 768, 704), 'ne', 64, 256, 448)
# Overlook balcony notch opening south onto Cargo Bay (+256..384)
carve((512, 384, 672, 448), 256, 384, 'loft', door=True)
room_lamps((-128, 384, 448, 576), 352, step=256, value=440)
room_lamps((-128, 576, 128, 704), 352, step=256, value=380)
room_lamps((384, 448, 768, 704), 448, step=256, value=480)
label(128, 480, 'CATWALK +128', 128)
label(576, 576, 'CONTROL LOFT +256', 256)

# 4. Twin Conduit Undercrofts (-128..128, sym=True -> SE + rotated NW)
# Chamber sits under the rotated south catwalk link (x in [0..640], y in [-768..-512])
carve((0, -768, 640, -512), -128, 128, 'conduit')
chamfer((0, -768, 640, -512), 'se', 64, -128, 128)
barrel_vault((0, -768, 640, -512), 'x', 64, 128, segs=4)
# Stairs rising north -128 -> 0 directly into Cargo Bay south end (8 steps = 256u run: y=-640..-384)
carve((512, -512, 640, -384), -128, 160, 'conduit')
stairs(512, -640, 640, -384, 'y', -128, 0, clip=True)
strip_ramp((512, -640, 640, -384), -80, 48, 112)
# Q2 64x64 func_plat lift riding -128 -> +128 straight into rotated South Catwalk Link!
# Note rotated copy of Catwalk Link (-128..448, 384..576) is (-448..128, -576..-384) at +128!
carve((32, -512, 96, -448), -144, 352, 'conduit', door=True)
plat((32, -512, 96, -448), -128, 128, tex='step_tread')
room_lamps((0, -768, 640, -512), 128, step=256, value=440)
ambient('drip', 320, -640, 0)
label(256, -640, 'CONDUIT -128', -128)

# 5. Q2-native freestanding tele_pad pair (sym=True -> 2 pads, -128 Conduit -> +256 Control Loft)
tele_pad(160, -640, -128, 576, 576, 256, 225, plinth=0, mat='pad_mat', frame='cop_trim', warp='pad_mat')

# 6. Spawns (10 DM spawns = 5 x SYM='rotate', + mandatory Yamagi info_player_start)
player_start(448, -320, 0, 45)
spawn(448, -320, 0, 45, 'bay_s')           # Cargo Bay south (+ rotated west bay north)
spawn(448, 320, 0, 315, 'bay_n_lo')        # Cargo Bay under catwalk (+ rotated copy)
spawn(-64, 544, 128, 0, 'catwalk_w')       # Catwalk Link west landing (+ rotated copy)
spawn(464, 624, 256, 315, 'loft_w')        # Upper Control Loft (+ rotated copy)
spawn(400, -688, -128, 135, 'conduit_e')   # Conduit Undercroft (+ rotated copy)
