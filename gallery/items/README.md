# Five-map item-placement survey

Snapshot: 2026-11-20. Local BSP29 copies of aerowalk, ztndm3, dapak12, naked3
and naked4, selected by the mapper as good references. The original BSPs are
not redistributed. `reference.json` retains each BSP SHA256, source-tool hashes,
raw item classes/flags/origins, quantities, projection status and directed pairs.
The adjacent figures show locations and route matrices, not balance rankings.

## Inventory and supply

| Map | RA / YA / GA | RL / LG | MH / Quad | H15 / H25 (HP) | Big / total crates | Loose rockets / cells / nails / shells |
| --- | --- | --- | --- | ---: | ---: | --- |
| aerowalk | 1 / 1 / 2 | 2 / 1 | 1 / 0 | 0 / 8 (200) | 0 / 12 | 20 / 24 / 100 / 0 |
| ztndm3 | 1 / 1 / 2 | 2 / 1 | 1 / 1 | 9 / 4 (235) | 7 / 13 | 30 / 24 / 175 / 60 |
| dapak12 | 1 / 1 / 2 | 2 / 1 | 1 / 1 | 7 / 2 (155) | 9 / 15 | 35 / 30 / 175 / 100 |
| naked3 | 1 / 1 / 1 | 2 / 1 | 1 / 0 | 3 / 7 (220) | 7 / 14 | 25 / 48 / 150 / 40 |
| naked4 | 1 / 2 / 1 | 2 / 1 | 1 / 0 | 4 / 6 (210) | 4 / 19 | 35 / 36 / 175 / 60 |

These are **embedded inventories**, not a recommendation to enable every item
in every mode. No listed pickup has the not-deathmatch flag, but other mod
conventions may suppress extra armor or powerups. Totals include special-access
locations such as Dapak12's deep supply stash. Loose quantities use standard
QW small/big crate definitions, not weapon pickup ammo, drops, timers or actual
available supply per minute. See [quantity assumptions](../../qmap/ITEMS.md).

Three maps use RA + YA + two GA; one substitutes a second YA for a GA. The
useful inference is to inspect alternate recovery/control opportunities, not
to declare four armor pickups universally correct. All five have two RLs and
one LG, so "put LG on the other side from RL" is incomplete: which RL, which
armor/MH, and which approach/control position? Four of the five duel classics
(five of six including `dm4` at `5/4`, giving `28 H15` vs `31 H25` = 47.5%
`H15`) also mix `H15` (`spawnflags & 1`, `items/r_item1.wav`) with `H25`
(`items/health1.wav`) — using `2×H15` (30 HP), `H15+H25` (40 HP), and `3×H15`
(45 HP) pockets to keep ordinary HP tight while giving different wings distinct
audio cues. The same four duel classics (five of six including `dm4` at `5/15`,
giving `32` big out of `88` crates = 36.4% big; `27/73` = 37.0% across the five
above) also mix big ammo crates (`spawnflags & 1`: 10 rockets, 12 cells, 50
nails, 40 shells) with small boxes (5 / 6 / 25 / 20) — concentrating supply
into a single contestable crate where a compact alcove or hotspot calls for it.

## Relative placement, not a minimum separation rule

The matrices distinguish direction, climb/drop and teleport links. Examples
of local ammo support coexist with reserves on longer rotations: modeled
weapon-to-ammo routes in ZTN can be around 48 units; Naked3 also has cell
reserves far from LG. An isolated crate can be intentional, but it needs a
route role rather than merely occupying empty floor.

For the most compact **supported** RL/LG/RA trio on each map:

| Map | Minimum three-location visit cost | Relative to map travel median | Common-eye samples |
| --- | ---: | ---: | --- |
| aerowalk | 1,550 | 1.69 | 0 / 256 |
| ztndm3 | 1,847 | 1.61 | 0 / 256 |
| dapak12 | 1,099 | 1.06 | 0 / 256 |
| naked3 | unknown | unknown | unknown |
| naked4 | unknown | unknown | unknown |

Costs are the existing movement model's units, not seconds or a guarantee of
visiting every pickup with real movement. Common-eye sampling is deterministic,
world-only, and limited to 1,200 units from each target; zero is not proof that
no control vantage exists. The latter two maps have an unresolved RA stance,
so they are not assigned zero cost, omitted without explanation, or graded bad.
Some reverse routes in the first three are also missing in the model even
though the maps are playable; inspect the nullable matrix, not just this table.

**Dapak12 is an important counterexample to a blanket distance rule:** a short
three-item visit can coexist with geometry that prevents a single sampled
standing position from seeing all three. Pair distances, route asymmetry,
height, exposure and nearby counters need to be read together. An item's eye
ray is not the same as weapon control or safety from splash.

### Which resources support which guns?

Directed model costs **from each premium resource to the nearest supported RL
and to LG** make the tradeoffs easier to inspect. Rounded units are not seconds;
the JSON retains both RL identities and both directions, not just this minimum.

| Map | Resource | To nearest RL | To LG |
| --- | --- | ---: | ---: |
| aerowalk | RA | 567 | 609 |
| aerowalk | YA | 999 | 1,832 |
| aerowalk | MH | 583 | 1,416 |
| ztndm3 | RA | 409 | 1,145 |
| ztndm3 | YA | 1,157 | 1,195 |
| ztndm3 | MH | 64 | 1,412 |
| dapak12 | RA | 144 | 907 |
| dapak12 | YA | 858 | 328 |
| dapak12 | MH | unknown | unknown |
| naked3 | RA | unknown | unknown |
| naked3 | YA | 840 | 125 |
| naked3 | MH | unknown | unknown |
| naked4 | RA | unknown | unknown |
| naked4 | YA1 | 821 | 1,246 |
| naked4 | YA2 | 774 | 1,195 |
| naked4 | MH | 490 | 1,916 |

ZTN's MH strongly favors a nearby RL route, whereas Dapak12 and Naked3 put YA
closer to LG than to either modeled RL. Aerowalk's RA has short routes to both
guns: this is another reason not to ban proximity without examining cover and
approaches. These observations describe routes, not ownership or a player's
ability to collect every resource uncontested. Lower-tier armor also matters:
Dapak12's two GAs have LG routes of 446 and 258 units, so useful recovery need
not be isolated from every strong weapon. Inspect the full matrices and play
the transitions rather than applying one preferred arrangement to every map.

## Unresolved endpoints

The model does not connect these sampled pickup stances:

- aerowalk: none.
- ztndm3: first H25 and Quad.
- dapak12: MH, Quad and the deep stash's H25/cells/rockets/shells/nails.
- naked3: RA and MH.
- naked4: RA.

This is **not evidence those items are unavailable in real play**. Projection,
limited running-gap/jump modeling, special access and scripted movement need
client inspection. All raw pickups remain in inventory; unsupported costs and
common-eye results are null. No universal reference ranges are derived by
silently replacing these unknowns with zero or Euclidean distance.

Running `qmap/itemprofile.py --rj` on the same five SHA256-matched BSPs resolves
**every** walk-unresolved major pickup above (`naked3` RA1/MH1, `naked4` RA1,
`dapak12` MH1/QUAD1, `ztndm3` H251/QUAD1, plus the climb back onto `aerowalk`
RA1); only `dapak12`'s deep supply stash stays unresolved.

## Duel respawn timing, cycling geometry, and sound range (5 classics)

To relate spatial spacing to QuakeWorld's live clocks — **20 s** armor (`RA`,
`YA`, `GA`) and ordinary health (`H15`, `H25`), ammo **30 s** in `dmm1` /
**15 s** in `dmm3` (weapons also respawn on a **30 s** clock in `dmm1`/TDM,
while standard QW KTX `/1on1` runs `dmm3` weapon-stay so duel weapon control is
positional rather than timer-based), and **MH** floating **20 s after** the picker's overstack decays
back to 100 HP — the table below converts directed `itemprofile.py --rj` routes on
the five duel classics (`dapak12` is the same 36-item layout as `ztndm6`, *The
Vomitorium*) into estimated transit seconds at stock walking speed (`320 u/s`;
typical QW bunnyhop `~450–500 u/s` runs ~1.4–1.6× faster on flat corridors).
For RJ-unlocked legs, physical time strips the synthetic `40 HP × 4u` health
weight and lists the RJ hop count explicitly:

| Map | `RA → YA` / `YA → RA` (walk; w/ RJ) | `RA ↔ YA` walk | `RA ↔ YA` w/ RJ | `RA ↔ MH` (walk; w/ RJ) | 3-item walk | 3-item w/ RJ | `RA ↔ YA` / `RA ↔ MH` 3D (vs. 1,000u clip) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aerowalk | 3.2s / —; 3.2s / 5.4s *(1 RJ)* | — | 8.6s *(1 RJ)* | —; 6.0s *(1 RJ)* | — | 8.6s *(1 RJ)* | 1,077u *(near clip)* / 721u *(within)* |
| ztndm3 | 3.5s / 6.5s; 3.5s / 4.2s *(1 RJ)* | 9.9s | 7.7s *(1 RJ)* | 4.4s; 4.4s *(0 RJ)* | 10.5s | 9.5s *(1 RJ)* | 839u *(within)* / 453u *(within)* |
| dapak12 | 1.8s / 6.4s; 1.8s / 4.5s *(1 RJ)* | 8.2s | 6.3s *(1 RJ)* | —; 10.3s *(2 RJ)* | — | 10.6s *(2 RJ)* | 856u *(within)* / 1,290u *(beyond)* |
| naked3 | —; 2.5s / 4.0s *(2 RJ)* | — | 6.5s *(2 RJ)* | —; 6.0s *(2 RJ)* | — | 8.6s *(2 RJ)* | 792u *(within)* / 260u *(within)* |
| naked4 | —; 4.3s / 5.2s *(2 RJ)* *(YA2: 2.6s/3.0s, 1 RJ)* | — | 9.5s *(2 RJ)* *(YA2: 5.6s, 1 RJ)* | —; 10.4s *(2 RJ)* | — | 12.0s *(2 RJ, YA1)* / 11.3s *(2 RJ, YA2)* | 831u *(within)* *(YA2 1,728u beyond)* / 1,353u *(beyond)* |

With `--rj` resolving the previously unknown perches, the **resource → nearest
RL / LG** table also completes for the four missing rows: `dapak12` MH → RL
`1,095u` (`2.9s`, 1 RJ) / LG `893u` (`2.8s`, 0 RJ); `naked3` RA → RL `660u`
(`1.6s`, 1 RJ) / LG `775u` (`2.4s`, 0 RJ) and MH → RL `160u` (`0.5s`, 0 RJ) /
LG `788u` (`2.5s`, 0 RJ); `naked4` RA → RL `215u` (`0.7s`, 0 RJ) / LG `1,035u`
(`3.2s`, 0 RJ).

Four gameplay patterns stand out across all five duel classics:

1. **Uncontested sweeps fit inside the 20 s clock:** `RA ↔ YA` round-trips take
   **8.2–9.9 s** walk-only on the two walk-connected maps (`dapak12`, `ztndm3`)
   and **6.3–9.5 s** best-with-RJ across all five maps (`5.6 s` via `naked4`
   `YA2`), while 3-item `RA + YA + MH` sweeps take **8.6–12.0 s** best-with-RJ
   (`10.5 s` walk-only on `ztndm3`). Transit time alone leaves ~8–11 s of
   margin inside a 20 s armor cycle, so an uncontested player *can* run a 2- or
   3-item loop.
2. **Drop-versus-climb asymmetry and RJ/HP taxes create the contest points:**
   on every map, leaving RA for YA is cheaper than returning (`ztndm3`
   `3.5s` down vs. `6.5s` walk / `4.2s` w/ 1 RJ back up; `dapak12` `1.8s` down
   vs. `6.4s` walk / `4.5s` w/ 1 RJ back up; `aerowalk`, `naked3`, and `naked4`
   require 1–2 RJs or tight gap jumps in the model (default 40 HP per RJ) to
   climb back to RA). Combined with MH's floating decay clock, contesting that slower or
   HP-taxed return — not raw transit duration exceeding 20 s — is what gives
   the trailing player an opening to break a lockout.
3. **1,000u pickup hearing range splits acoustic hubs from quiet wings:** stock
   QuakeWorld pickup sounds (`ATTN_NORM`) are multicast to clients in the
   server's **PHS** (Potentially Hearable Set) and attenuate linearly to zero
   at **1,000u in 3D** (volume is already faint near 850–950u, and actual
   distance is player-origin to listener-origin rather than item center to item
   center, so item-to-item 3D distance is banded as `< 900u` within,
   `900–1,100u` near clip, `> 1,100u` beyond). Two maps place a major pair
   cleanly beyond `1,000u` while keeping a third major within range of both
   (`dapak12` RA↔MH `1,290u` beyond while YA sits at `856u` from RA and `537u`
   from MH; `naked4` RA↔MH `1,353u` and RA↔YA2 `1,728u` beyond while MH sits
   at `711u` from YA1 and near the clip at `989u` from YA2), and `aerowalk`
   places RA↔YA right near the clip (`1,077u`) while MH sits well inside range
   of both (`721u` / `416u`). Meanwhile `ztndm3` (`453–841u`) and `naked3`
   (`260–948u`, with MH↔YA near the clip at `948u`) keep all three majors under
   `1,000u`. On **all five maps**, 100% of minor pickups (`H15`/`H25`/ammo;
   per-map medians `348–464u` and max `869u` on `aerowalk`, measured by 3D
   distance between `[center_xy[0], center_xy[1], origin[2]]` points to the
   nearest `RA`/`YA`/`MH`) lie within `1,000u` of at least one major — making
   minor pickups a real stealth-versus-supply tradeoff.
4. **Minor supplies live in compact pockets, not open-floor confetti:**
   single-linkage 3D clustering at `≤ 128u` on minor pickup centers
   (`[center_xy[0], center_xy[1], origin[2]]` across `H15`/`H25`/ammo) puts
   **103 of 123 (~84%)** minor pickups into **7–10 multi-item pockets per map**
   (2–5 items each: `aerowalk` 8, `ztndm3` 7, `dapak12` 9, `naked3` 8, `naked4`
   10 — such as `2×H25`, `2×rockets`, `2×cells`, `3×H15` hallway runs, or
   health+ammo alcove pairs), plus **2–7 singleton boxes** (`10–15` total minor
   clusters per map), leaving main duel arenas uncluttered while giving
   corners, side alcoves, and transit bends a clear purpose.

## Larger QuakeWorld reference maps

Running the same `qmap/itemprofile.py` pipeline on ten well-regarded larger QW maps (six custom
multi-player classics + four canonical 4v4 TDM classics; BSPs not redistributed) extends the
embedded inventory and trio-control picture beyond compact duel maps:

| Map | Travel med | RA / YA / GA | RL / LG / GL | MH / Quad / Pent / Ring | H15 / H25 (HP) | Big / total crates | Loose R / C / N / S | Supported RL+LG+res trios | Max common-eye |
|---|---:|---|---|---|---:|---:|---|---|---|
| skull | 905 | 1 / 1 / 1 | 2 / 1 / 1 | 1 / 0 / 0 / 0 | 0 / 8 (200) | 1 / 8 | 25 / 12 / 0 / 40 | 8 / 8 | 0 / 256 |
| bravado | 966 | 1 / 1 / 1 | 2 / 1 / 1 | 1 / 1 / 0 / 0 | 2 / 7 (205) | 0 / 11 | 15 / 24 / 75 / 20 | 0 / 8 *(2 unres)* | unknown |
| spinev2 | 1014 | 1 / 1 / 1 | 2 / 1 / 1 | 1 / 0 / 0 / 0 | 5 / 2 (125) | 5 / 15 | 30 / 30 / 225 / 0 | 8 / 8 | 0 / 256 |
| ultrav | 1097 | 0 / 2 / 1 | 3 / 1 / 1 | 0 / 1 / 0 / 0 | 7 / 0 (105) | 2 / 11 | 30 / 42 / 0 / 0 | 9 / 9 | 0 / 256 |
| schloss | 1616 | 1 / 2 / 0 | 2 / 0 / 1 | 2 / 1 / 1 / 1 | 6 / 8 (290) | 5 / 17 | 30 / 0 / 250 / 120 | — *(no LG)* | — |
| cmt4 | 1738 | 1 / 1 / 0 | 2 / 1 / 1 | 2 / 1 / 1 / 0 | 0 / 24 (600) | 0 / 28 | 20 / 54 / 275 / 80 | 0 / 8 *(8 unres)* | unknown |
| dm3 | 1939 | 1 / 1 / 0 | 1 / 1 / 1 | 3 / 1 / 1 / 1 | 3 / 4 (145) | 12 / 30 | 50 / 24 / 375 / 260 | 5 / 5 | 0 / 256 |
| e2m2tdm | 2162 | 1 / 1 / 1 | 1 / 1 / 2 | 2 / 1 / 0 / 0 | 4 / 10 (310) | 8 / 15 | 30 / 30 / 125 / 140 | 5 / 5 | 0 / 256 |
| cmt3 | 2189 | 1 / 1 / 0 | 1 / 1 / 1 | 1 / 1 / 1 / 1 | 8 / 5 (245) | 5 / 17 | 25 / 24 / 200 / 100 | 3 / 3 | 0 / 256 |
| e1m2 | 2277 | 0 / 1 / 1 | 1 / 0 / 1 | 1 / 1 / 0 / 0 | 12 / 12 (480) | 8 / 21 | 15 / 0 / 275 / 300 | — *(no LG; 6 unres)* | — |

Two patterns stand out alongside the five compact classics:
1. **Zero common-eye trio control holds at every scale:** every single supported RL + LG +
   armor/MH trio across `spinev2`, `skull`, `ultrav`, `dm3`, `cmt3`, and `e2m2tdm` (38 trios across
   six maps) has **0 / 256 common-eye samples**, matching all supported `RL + LG + RA/MH` trios on
   the five compact classics (only `RL1 + LG1 + YA1` on `ztndm3` at `7 / 256` and `naked4` at
   `4 / 256` show small slivers).
2. **4v4 TDM scales into powerups and recovery, not extra RLs:** whereas the custom multi-player
   maps carry 2–3 RLs, the four canonical 4v4 TDM classics (`dm3`, `e2m2tdm`, `cmt3`, `e1m2`) all
   keep **1 RL** and **2–3 armors**, shifting supply into 1–3 MHs, Quad/Pent/Ring, and substantial
   nail/shell/health reserves.

## Reproduce

From the toolkit root, with the BSP files available locally:

```bash
python3 qmap/itemprofile.py \
  /your/maps/aerowalk.bsp /your/maps/ztndm3.bsp /your/maps/dapak12.bsp \
  /your/maps/naked3.bsp /your/maps/naked4.bsp \
  --json gallery/items/reference.json --png-dir gallery/items

# With rocket-jump routing (CLI stdout prints all walk/RJ 2-item & 3-item cycles and 3D clip bands):
python3 qmap/itemprofile.py \
  /your/maps/aerowalk.bsp /your/maps/ztndm3.bsp /your/maps/dapak12.bsp \
  /your/maps/naked3.bsp /your/maps/naked4.bsp \
  --rj --json /tmp/duel_items_rj.json
```

Requires the same NumPy/numba stack as vprofile, plus matplotlib for figures.
Read [the tool contract and limitations](../../qmap/ITEMS.md). When comparing a
new placement, keep the geometry, model and sample fixed, use `--move` or a
fresh compiled BSP, and verify actual pickup/spawn behavior separately.
