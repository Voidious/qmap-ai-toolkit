# =========================================================================
# q2_duel_turbine ("Turbine Hall") — Asymmetric Quake 2 Duel Example
#
# Four interconnected tiers (exact 128u upper intervals for clean wall courses):
#   -96 : SW Coolant Sump (MH, tele_pad up to NE +256, stairs to West 0 & South 0)
#     0 : Central Turbine Atrium (sky oculus, stepped plinth w/ JA), West Boiler Bay (RL),
#         South Generator Hall (SSG/CG), East Reactor Shaft (GL, func_plat 0->256,
#         tele_pad 0->NW 128), plus stacked North Underpass under the +128 Gallery
#  +128 : NW Catwalk Gallery (CA/HB, sheltered CA<->MH comeback loop behind central
#         baffle walls), Hub north overlook bridge, 6-shard catwalk, SE Rail Balcony (RG)
#  +256 : NE Upper Rail Deck (BA, func_plat arrival, Sump tele_pad arrival, stairs
#         down to NW +128 and SE +128, baffled from NW Gallery & Hub)
# =========================================================================

# 1. Central Turbine Atrium (0..384) with sky oculus, stepped central plinth & +128 north bridge
carve((-256, -256, 256, 256), 0, 384, 'hub', primary=True)
oculus((-96, -96, 96, 96), 384)
fill((-64, -64, 64, 64), BOT, 32, None)
pyramid((-64, -64, 64, 64), 32, ('-x', '+x', '-y', '+y'))
inlay((-64, -64, 64, 64), 32, 'stand_top')
chamfer((-256, -256, 256, 256), 'sw', 64, 0, 384)
chamfer((-256, -256, 256, 256), 'se', 64, 0, 384)
# Stacked +128 overlook bridge across north edge of hub to East connector (0..112 clear underneath)
fill((-192, 144, 256, 256), 112, 128, 'bridge')
fill((-192, 144, -160, 176), 0, 112, 'pillar')
fill((160, 144, 192, 176), 0, 112, 'pillar')
room_lamps((-256, -256, 256, 128), 384, step=256, value=540)
point_light(0, 0, 256, 360, color='255 216 168')
point_light(0, 192, 80, 210, color='255 214 166')
label(0, -160, 'TURBINE HUB 0', 0)

# 2. West Boiler Bay (0..320) — gabled roof, trusses, RL, stairs up to NW +128 & down to SW -96
arch_door((-320, -64, -256, 64), 'y', 0, 160, 'hub', arch_h=48, trim=True)
carve((-704, -192, -320, 256), 0, 320, 'west')
chamfer((-704, -192, -320, 256), 'ne', 64, 0, 256)
gable_ceil((-704, -192, -320, 256), 'x', 256, 320)
truss((-704, -48, -320, -24), 'x', 256, 320, beam_h=16, knee=24, tex='haz_trim')
truss((-704, 112, -320, 136), 'x', 256, 320, beam_h=16, knee=24, tex='haz_trim')
# Clipped stairs rising north 0 -> +128 into NW Gallery
carve((-704, 256, -576, 512), 0, 384, 'west')
stairs(-704, 256, -576, 512, 'y', 0, 128, clip=True)
strip_ramp((-704, 256, -576, 512), 48, 176, 112)
room_lamps((-704, -192, -320, 256), 320, step=256, value=480)
room_lamps((-704, 256, -576, 512), 384, step=256, value=380)
ambient('machinery', -512, 32, 96)
label(-512, 128, 'BOILER BAY 0', 0)

# 3. South-West Coolant Sump (-96..256) — MH, two broad climbs out, Q2 tele_pad up to NE +256
carve((-704, -704, -192, -320), -96, 256, 'sump')
chamfer((-704, -704, -192, -320), 'sw', 64, -96, 256)
# Shallow decorative coolant basin (-112..-96, 16u walkable step-out)
carve((-512, -512, -352, -416), -112, -96, 'sump')
liquid((-512, -512, -352, -416), -112, -96, tex='cool_water')
# North stairs (-96 -> 0) into West Boiler Bay
carve((-640, -320, -512, -192), -96, 192, 'sump')
stairs(-640, -384, -512, -192, 'y', -96, 0, clip=True)
# East stairs (-96 -> 0) into South Generator Hall
carve((-192, -576, -64, -448), -96, 192, 'sump')
stairs(-256, -576, -64, -448, 'x', -96, 0, clip=True)
# Overlook window from South Hall down into Sump
carve((-192, -384, -64, -320), 0, 192, 'sump', door=True)
room_lamps((-704, -704, -192, -320), 256, step=256, value=460)
ambient('drip', -432, -464, 32)
label(-432, -624, 'COOLANT SUMP -96', -96)

# 4. South Generator Hall (0..288) — barrel vault, hub arch, stairs up to SE Rail Balcony (+128)
arch_door((-64, -320, 64, -256), 'x', 0, 160, 'hub', arch_h=48, trim=True)
carve((-64, -704, 448, -320), 0, 288, 'south')
barrel_vault((-64, -704, 448, -320), 'x', 224, 288, segs=4)
# Central cover pillar breaking long South-to-Sump/SE sightlines
fill((96, -512, 160, -448), 0, 224, 'pillar')
# Stairs rising east 0 -> +128 up to SE Rail Balcony
stairs(192, -704, 448, -576, 'x', 0, 128, clip=True)
strip_ramp((192, -704, 448, -576), 48, 176, 112)
# Ground doorway east into East Reactor Shaft (under SE Balcony)
carve((384, -480, 448, -352), 0, 112, 'south', door=True)
room_lamps((-64, -704, 448, -320), 288, step=256, value=480)
label(160, -384, 'GENERATOR 0', 0)

# 5. North-West Catwalk Gallery (+128..384) + Stacked North Underpass (0..112)
# Sheltered NW Gallery (baffled from East +256 Deck so CA<->MH comeback loop stays shielded!)
carve((-704, 512, -320, 704), 128, 384, 'gal')
carve((-320, 256, 192, 640), 128, 384, 'gal')
# Overlook balcony south onto West Boiler Bay (drop-down shortcut to RL)
carve((-448, 256, -320, 512), 128, 384, 'gal')
fill((-448, 256, -320, 512), 112, 128, 'bridge')
# Solid baffle pier in NW Gallery breaking cross-gallery LOS to Upper Deck stair mouth
fill((-128, 416, -64, 512), 128, 384, 'pillar')
# Stacked ground underpass (0..112) connecting Hub (y=256) east to East Shaft (x=384)
carve((-192, 256, 384, 416), 0, 112, 'hub')
point_light(-64, 336, 80, 220, color='255 218 176')
point_light(192, 336, 80, 220, color='255 218 176')
room_lamps((-704, 512, -320, 704), 384, step=256, value=460)
room_lamps((-320, 256, 192, 640), 384, step=256, value=480)
label(-512, 624, 'NW GALLERY +128', 128)
label(48, 336, 'UNDERPASS 0 / CATWALK 128', 128)

# 6. East Reactor Shaft (0..448) — tall vertical shaft, SE Rail Balcony (+128), func_plat (0->256)
arch_door((256, -64, 384, 64), 'y', 0, 160, 'hub', arch_h=48, trim=True)
carve((384, -480, 704, 416), 0, 448, 'east')
chamfer((384, -480, 704, 416), 'se', 64, 0, 112)
# Baffle connector arch between Hub +128 bridge & East Shaft (0..112 underpass runs below)
carve((192, 144, 384, 256), 128, 288, 'gal', door=True)
# SE Rail Balcony (+128..448) stacked over south end of East Shaft (RG)
carve((448, -704, 704, -480), 128, 448, 'gal')
fill((448, -480, 704, -320), 112, 128, 'bridge')
fill((448, -352, 480, -320), 0, 112, 'pillar')
# Stairs along east wall rising north +128 -> +256 to Upper Rail Deck (8 steps = 256u run)
fill((576, -320, 704, -64), 112, 128, 'bridge')
stairs(576, -320, 704, -64, 'y', 128, 256, base=112, clip=True)
room_lamps((384, -480, 704, 416), 448, step=256, value=560)
point_light(544, -384, 80, 220, color='255 214 172')
point_light(480, 128, 120, 280, color='255 214 172')
ambient('drone', 512, 0, 144)
label(464, 0, 'REACTOR SHAFT 0', 0)
label(576, -592, 'SE RAIL BALCONY +128', 128)

# 7. North-East Upper Rail Deck (+256..448) — BA, func_plat arrival, Sump tele_pad arrival
# East overhanging balcony deck (+256, slab 240..256, open air 0..240 underneath)
fill((512, -64, 704, 416), 240, 256, 'bridge')
fill((512, -64, 544, -32), 0, 240, 'pillar')
fill((512, 288, 544, 320), 0, 240, 'pillar')
# Solid low-visibility parapet/column screen on west edge of +256 deck (prevents oppressive perch)
fill((512, 160, 544, 288), 256, 384, 'pillar')
# North-East enclosed upper hall (+256..448, disjoint from gal x<=192 -> clean walls & floor!)
carve((320, 416, 704, 704), 256, 448, 'upper')
chamfer((320, 416, 704, 704), 'ne', 64, 256, 448)
# Enclosed stair corridor rising east +128 -> +256 from NW Gallery (8 steps = 256u run: x=64..320)
carve((64, 512, 320, 640), 128, 448, 'upper')
stairs(64, 512, 320, 640, 'x', 128, 256, clip=True)
strip_ramp((64, 512, 320, 640), 176, 304, 112)
# Q2 func_plat lift (64x64 exact 1:1 tile!) rising from East Shaft floor 0 -> +256 deck
carve((608, 64, 672, 128), -16, 448, 'east', door=True)
plat((608, 64, 672, 128), 0, 256, tex='step_tread')
room_lamps((320, 416, 704, 704), 448, step=256, value=480)
label(528, 560, 'UPPER RAIL DECK +256', 256)

# 8. Q2-native freestanding tele_pad pairs (64x64 dmspot pad framed on pad_mat, zero bk_* strings)
# Teleporter 1: SW Coolant Sump (-96) -> NE Upper Rail Deck (+256)
tele_pad(-544, -592, -96, 512, 624, 256, 225, plinth=0, mat='pad_mat', frame='haz_trim', warp='pad_mat')
# Teleporter 2: East Reactor Shaft (0) -> NW Catwalk Gallery (+128)
tele_pad(448, -224, 0, -592, 624, 128, 0, plinth=0, mat='pad_mat', frame='haz_trim', warp='pad_mat')

# 9. Spawns (6 DM spawns + mandatory Yamagi info_player_start; 1 mutual LOS pair, buffered from BA/MH)
player_start(-640, -128, 0, 45)
spawn(-640, -128, 0, 45, 'boiler_s')       # West Boiler Bay south (fast RL/Sump recovery)
spawn(-384, 624, 128, 315, 'nw_gal')       # NW Gallery west (fast CA/HB recovery)
spawn(32, 464, 128, 270, 'north_gal')      # North Gallery east of baffle pier (fast HB/CA/stairs)
spawn(32, -624, 0, 45, 'south_gen')        # South Generator Hall (fast SSG/CG recovery)
spawn(576, -256, 0, 90, 'east_s')          # East Shaft south underpass (fast GL/CG/tele)
spawn(-128, -208, 0, 45, 'hub_sw')         # Central Hub SW (fast JA/RL/SSG, out of MH/BA LOS)
