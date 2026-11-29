"""Dark underground techno visual style taxonomy (8 train + 2 strict zero-shot holdouts).

Tuned specifically for minimal techno, industrial rumble, Berlin dub, acid 303,
hypnotic minimal, and Detroit electro.
"""

from __future__ import annotations

from phasenraum.schema import StyleFamilySpec, TechnoSubgenre

STYLE_FAMILIES: dict[str, StyleFamilySpec] = {
    "brutalist_monolith_shadows": StyleFamilySpec(
        style_id="brutalist_monolith_shadows",
        display_name="Brutalist Monolith Shadows",
        split="train",
        visual_grammar=(
            "Raw Berlin industrial concrete monoliths, stark architectural perspective slabs, "
            "razor-thin sodium-vapor slit illumination piercing deep shadow corridors, and mineral soot grain."
        ),
        key_primitives=["sdBox", "sdSegment", "radialGlow", "paperGrain", "fbm"],
        palette_hint="pitch concrete charcoal, cold ash slate, restrained sodium-vapor amber slits",
        sonic_affinity=["industrial_rumble", "minimal_techno", "berlin_dub"],
    ),
    "crt_phosphor_oscilloscope": StyleFamilySpec(
        style_id="crt_phosphor_oscilloscope",
        display_name="CRT Phosphor Oscilloscope",
        split="train",
        visual_grammar=(
            "Analog hardware X-Y Lissajous phase traces burned onto dark curved CRT glass, "
            "fine calibration graticule hairlines, scanline bloom, and glowing phosphor persistence trails."
        ),
        key_primitives=["sdSegment", "sdCircle", "radialGlow", "prevSample", "paperGrain"],
        palette_hint="obsidian CRT glass, stark phosphor emerald-cyan beam, dim steel reticle",
        sonic_affinity=["detroit_electro", "hypnotic_minimal", "acid_303"],
    ),
    "acid_thermal_corrosion": StyleFamilySpec(
        style_id="acid_thermal_corrosion",
        display_name="Acid Thermal Corrosion",
        split="train",
        visual_grammar=(
            "Chemically etched obsidian zinc plates split by curl-warped Voronoi corrosion channels, "
            "caustic toxic-chartreuse resonant filaments, and tarnished mercury edge oxidation."
        ),
        key_primitives=["voronoi", "curlNoise", "watercolorEdge", "radialGlow", "prevSample"],
        palette_hint="pitch obsidian void, toxic acid chartreuse veins, cold tarnished silver ridges",
        sonic_affinity=["acid_303", "industrial_rumble", "detroit_electro"],
    ),
    "dub_tape_echo_fog": StyleFamilySpec(
        style_id="dub_tape_echo_fog",
        display_name="Dub Tape Echo Fog",
        split="train",
        visual_grammar=(
            "Basic Channel monochromatic charcoal fog, dense analog magnetic tape hiss grain, "
            "cavernous sub-frequency standing waves, and slowly decaying horizontal echo feedback."
        ),
        key_primitives=["fbm", "curlNoise", "paperGrain", "prevSample", "radialGlow"],
        palette_hint="deep coal charcoal, damp graphite slate, subtle cold silver-steel mist",
        sonic_affinity=["berlin_dub", "hypnotic_minimal", "minimal_techno"],
    ),
    "nocturnal_sonar_telemetry": StyleFamilySpec(
        style_id="nocturnal_sonar_telemetry",
        display_name="Nocturnal Sonar Telemetry",
        split="train",
        visual_grammar=(
            "Subterranean bunker polar radar console, sweeping logarithmic sonar arc, "
            "hair-thin concentric range rings, radial tick markers, and restrained phase ping blips."
        ),
        key_primitives=["sdCircle", "sdSegment", "opRepeatPolar", "radialGlow", "prevSample"],
        palette_hint="void abyssal navy-black, razor ice-steel hairlines, faint cold-amber telemetry pings",
        sonic_affinity=["hypnotic_minimal", "minimal_techno", "detroit_electro"],
    ),
    "industrial_slag_fracture": StyleFamilySpec(
        style_id="industrial_slag_fracture",
        display_name="Industrial Slag Fracture",
        split="train",
        visual_grammar=(
            "Cracked matte-black volcanic slag crust fractured along jagged Voronoi fault lines, "
            "deep furnace ember-crimson light pulsing through tectonic seams on sub-kick impact."
        ),
        key_primitives=["voronoi", "fbm", "radialGlow", "prevSample", "paperGrain"],
        palette_hint="matte blackened basalt, soot ash, deep furnace crimson and burnt ember cracks",
        sonic_affinity=["industrial_rumble", "acid_303", "berlin_dub"],
    ),
    "op_art_void_interference": StyleFamilySpec(
        style_id="op_art_void_interference",
        display_name="Op-Art Void Interference",
        split="train",
        visual_grammar=(
            "Ryoji Ikeda / Raster-Noton stark monochrome precision: pure void black ground, "
            "Chladni acoustic standing-wave bands, micro-barcode scanlines, and surgical phase tension bars."
        ),
        key_primitives=["sdBox", "sdCircle", "inkHatch", "paperGrain", "opRepeatPolar"],
        palette_hint="pure void black, stark silver-bone monochrome lines, cold titanium grey",
        sonic_affinity=["minimal_techno", "hypnotic_minimal", "detroit_electro"],
    ),
    "xerox_zine_noir": StyleFamilySpec(
        style_id="xerox_zine_noir",
        display_name="Xerox Zine Noir",
        split="train",
        visual_grammar=(
            "Underground warehouse flyer photocopied noir: harsh high-contrast toner halftone grain, "
            "sliced brutalist geometric masks, distressed ink bleed, and surgical oxidized crimson overprint."
        ),
        key_primitives=["paperGrain", "inkHatch", "watercolorEdge", "sdCircle", "sdBox", "opRepeatPolar"],
        palette_hint="heavy photocopier carbon black, bleached newsprint silver-grey, sparse blood crimson",
        sonic_affinity=["acid_303", "industrial_rumble", "minimal_techno"],
    ),
    # Strictly held-out zero-shot evaluation families (never seen in Stage 1 SFT or Stage 2 RL)
    "ferrofluid_obsidian_spikes": StyleFamilySpec(
        style_id="ferrofluid_obsidian_spikes",
        display_name="Ferrofluid Obsidian Spikes",
        split="holdout",
        visual_grammar=(
            "Sculptural liquid-black magnetic ferrofluid spikes forming dark radial standing-wave rosettes "
            "with razor-sharp cold mercury rim highlights against pitch void."
        ),
        key_primitives=["voronoi", "opRepeatPolar", "opSmoothUnion", "radialGlow", "fbm"],
        palette_hint="liquid obsidian black, sharp cold mercury silver ridges, faint indigo oil sheen",
        sonic_affinity=["industrial_rumble", "acid_303", "hypnotic_minimal"],
    ),
    "infrared_bunker_lidar": StyleFamilySpec(
        style_id="infrared_bunker_lidar",
        display_name="Infrared Bunker LiDAR",
        split="holdout",
        visual_grammar=(
            "Nocturnal subterranean thermal/LiDAR depth scan with eerie dark elevation isolines, "
            "faint scanner sweep bands, and sparse cold-emerald topographic contour telemetry."
        ),
        key_primitives=["fbm", "curlNoise", "radialGlow", "prevSample", "paperGrain"],
        palette_hint="deep night-vision obsidian, muted toxic-emerald isolines, cold gunmetal shadows",
        sonic_affinity=["berlin_dub", "minimal_techno", "hypnotic_minimal"],
    ),
}

TRAIN_STYLE_IDS: list[str] = [k for k, v in STYLE_FAMILIES.items() if v.split == "train"]
HOLDOUT_STYLE_IDS: list[str] = [k for k, v in STYLE_FAMILIES.items() if v.split == "holdout"]

TECHNO_SUBGENRE_BRIEFS: dict[TechnoSubgenre, str] = {
    "minimal_techno": "126-132 BPM stark Berlin minimal techno: surgical dry sub-kick, click-and-cut micro-percussion, restrained sub-bass tension.",
    "hypnotic_minimal": "130-136 BPM hypnotic underground techno: relentless sub-kick, rolling polymetric Euclidean FM pulses, dark evolving resonant harmonics.",
    "industrial_rumble": "136-144 BPM warehouse industrial techno: overdriven pitch-dropped kick, cavernous low-passed sidechained rumble, metallic FM iron clangs.",
    "berlin_dub": "122-129 BPM deep Berlin dub techno: heavy cavernous sub pulse, minor chord stabs dissolving into dark filtered tape delay and vinyl haze.",
    "acid_303": "132-140 BPM dark mathematical acid techno: punchy 4/4 kick with squelching diode-filtered resonant 303 bassline and sharp metallic hats.",
    "detroit_electro": "128-136 BPM dark Detroit electro: syncopated broken kick-snare math, cold electro pulse bass, glassy Karplus-Strong metallic leads.",
}
