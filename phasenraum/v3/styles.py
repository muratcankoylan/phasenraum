"""Multi-style visual taxonomy (4 train + 2 strict zero-shot holdout) and CLAP timbre vocabulary for v3."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class V3StyleSpec:
    id: str
    name: str
    split: str  # "train" | "holdout"
    director_brief: str
    siglip_pos_prompts: tuple[str, str]
    siglip_neg_prompts: tuple[str, str]
    cc0_search_queries: tuple[str, ...]
    recommended_genres: tuple[str, ...]


V3_STYLES: dict[str, V3StyleSpec] = {
    "macro_fluid_mineral": V3StyleSpec(
        id="macro_fluid_mineral",
        name="Macro Fluid Mineral",
        split="train",
        director_brief=(
            "Dark macro photography of immiscible viscous liquid pigments, obsidian oil ink, molten copper/pewter "
            "heightfield folds, capillary ink-iris blooms, and suspended metallic mica dust under grazing studio lighting. "
            "Use Buffer A for fluid advection trails and pigment shear; compute finite-difference 3D normals and specular "
            "highlights in Image. Keep deep obsidian cavities and crisp wet speculars; avoid washed-out pastel fog."
        ),
        siglip_pos_prompts=(
            "macro photography of glossy viscous metallic liquid paint, dark obsidian ink, copper gold mica mineral pigment swirling in moody studio lighting",
            "cinematic macro fluid cinema, wet reflective mercury pewter droplets and iridescent mineral folds with 3D surface tension",
        ),
        siglip_neg_prompts=(
            "flat neon wireframe grid, garish bright rainbow cartoon clipart, basic 2D vector circle",
            "blank uniform solid screen, washed out pale cream overexposure, grainy television static",
        ),
        cc0_search_queries=(
            "macro liquid paint ink oil dark",
            "molten metal copper lava macro texture",
            "ink in water dark background photography",
            "ferrofluid oil slick macro photography",
        ),
        recommended_genres=("techno", "ambient", "downtempo"),
    ),
    "brutalist_raymarch_arch": V3StyleSpec(
        id="brutalist_raymarch_arch",
        name="Brutalist Raymarched Architecture",
        split="train",
        director_brief=(
            "True 3D SDF raymarched brutalist concrete architecture: monumental colonnades, recessed monolith chambers, "
            "repeating geometric vaults, dramatic volumetric shaft lighting, ambient occlusion in deep crevices, and "
            "moving camera travel driven by uCameraZ and uSongProgress. Use Buffer A for temporal light-shaft persistence "
            "or depth-aware fog bloom, and raymarch clean architectural SDFs (`sdBox`, `sdCylinder`, `opRepLim`, `smin`) in Image."
        ),
        siglip_pos_prompts=(
            "monumental dark brutalist concrete architecture, dramatic chiaroscuro light shafts, cavernous geometric monolith hall photography",
            "minimalist architectural concrete corridor in deep shadow with dramatic rim lighting and geometric precision",
        ),
        siglip_neg_prompts=(
            "flat 2D rainbow gradient, blurry abstract blob, cartoon drawing without 3D perspective",
            "overexposed white screen, random colorful noise, low contrast flat gray rectangle",
        ),
        cc0_search_queries=(
            "brutalist concrete architecture shadow monochrome",
            "modernist concrete building geometry dark",
            "concrete tunnel architectural symmetry shadow",
            "monolithic concrete museum interior light shaft",
        ),
        recommended_genres=("techno", "industrial", "orchestral", "hiphop"),
    ),
    "volumetric_laser_haze": V3StyleSpec(
        id="volumetric_laser_haze",
        name="Volumetric Laser & Atmospheric Haze",
        split="train",
        director_brief=(
            "Underground club and light-installation cinematography: razor-sharp collimated optical laser planes, "
            "slit-scan refraction fans, caustic light beams slicing through turbulent dark atmospheric fog, and "
            "deep architectural darkness around the beams. Use Buffer A for smoky scatter persistence and afterimage "
            "trails; compose multi-layer volumetric beams (`glowLine`, `sdSegment`, `fbm` fog attenuation) reacting tightly to kicks and transients."
        ),
        siglip_pos_prompts=(
            "dramatic architectural laser light beams slicing through dark atmospheric concert haze, volumetric fog stage lighting photography",
            "minimalist dark light art installation with sharp optical beams, caustics, and moody smoky shadows",
        ),
        siglip_neg_prompts=(
            "flat solid screen, cluttered daytime photo, garish cartoon rainbow text, flat 2D solid circle",
            "washed out white glare, pure static noise, low contrast muddy beige blur",
        ),
        cc0_search_queries=(
            "laser light beam dark smoke concert stage",
            "light installation dark room fog beam",
            "sunbeam volumetric light shaft dark cave",
            "neon optical light refraction dark photography",
        ),
        recommended_genres=("dnb", "techno", "idm", "hiphop"),
    ),
    "reaction_diffusion_bio": V3StyleSpec(
        id="reaction_diffusion_bio",
        name="Reaction-Diffusion & Cellular Morphogenesis",
        split="train",
        director_brief=(
            "True stateful 2-pass Gray-Scott reaction-diffusion and biological morphogenesis rendered like dark "
            "scanning electron microscopy or deep-sea bioluminescent coral ridges. Buffer A MUST evolve continuous "
            "activator/inhibitor chemical fields using `laplacianA(uv)` (with feed/kill rates modulated by uHarmonic, "
            "uKickEnv, uMorph, and uP0..uP4). Image computes crisp 3D surface normals from Buffer A concentration gradients "
            "with subsurface scatter and dark organic cavity occlusion."
        ),
        siglip_pos_prompts=(
            "macro dark photography of organic cellular coral labyrinth ridges, Turing reaction diffusion morphogenesis pattern, microscopic relief",
            "bioluminescent deep sea organic tissue filaments and labyrinthine microscopic texture with sharp chiaroscuro depth",
        ),
        siglip_neg_prompts=(
            "plain solid color, basic straight grid lines, flat 2D cartoon icon, harsh white flash",
            "blurry unstructured gray wash, random salt-and-pepper TV snow",
        ),
        cc0_search_queries=(
            "brain coral labyrinth macro texture pattern",
            "electron microscope cellular biological pattern",
            "lichen slime mold macro organic texture dark",
            "bioluminescent jellyfish deep sea dark macro",
        ),
        recommended_genres=("idm", "ambient", "orchestral", "dnb"),
    ),
    # --- STRICT ZERO-SHOT HOLDOUT VISUAL STYLES (NEVER SEEN IN TRAINING) ---
    "lidar_topography_grid": V3StyleSpec(
        id="lidar_topography_grid",
        name="LiDAR Topography & Radar Scan",
        split="holdout",
        director_brief=(
            "Strict zero-shot technical cartography & aerial LiDAR scan aesthetic: 3D perspective terrain heightfields "
            "rendered as crisp luminous elevation contour lines, point-cloud sample dots, infrared depth heat bands, "
            "and sweeping radar scan planes over pitch-dark void. Use Buffer A for radar sweep persistence and echo "
            "trails; project perspective terrain contours and elevation ridges in Image driven by sub-bass and kick pulses."
        ),
        siglip_pos_prompts=(
            "aerial dark infrared lidar topography point cloud terrain scan, crisp glowing contour lines over pitch black ground",
            "scientific elevation radar terrain mesh visualization, dark monochrome topographic contour map with precise luminous depth scan",
        ),
        siglip_neg_prompts=(
            "soft blurry watercolor blob, flat uniform gray screen, messy rainbow cartoon",
            "washed out overexposed glare, static white noise",
        ),
        cc0_search_queries=(
            "lidar terrain elevation map topography",
            "topographic contour map dark terrain",
            "radar satellite terrain scan earth night",
            "infrared thermal landscape photography",
        ),
        recommended_genres=("techno", "dnb", "idm"),
    ),
    "analog_oscilloscope_crt": V3StyleSpec(
        id="analog_oscilloscope_crt",
        name="Analog Oscilloscope & Phosphor CRT",
        split="holdout",
        director_brief=(
            "Strict zero-shot laboratory vector oscilloscope & analog CRT aesthetic: razor-sharp glowing phosphor "
            "Lissajous figures, phase-modulated harmonic waveforms, subtle CRT glass curvature, dark graticule ticks, "
            "and realistic long-exposure phosphor persistence trails in Buffer A (`uFeedback` decay with gentle bloom). "
            "Avoid generic rainbow clutter; use authentic P1/P31 emerald, amber, or cold tungsten phosphor over deep CRT charcoal."
        ),
        siglip_pos_prompts=(
            "analog laboratory CRT oscilloscope screen glowing green or amber phosphor Lissajous vector waveform on dark glass",
            "retro vector oscilloscope synth waveform trace with luminous phosphor persistence glow and dark graticule",
        ),
        siglip_neg_prompts=(
            "thick opaque painterly blobs, bright daytime photo, flat washed out beige screen",
            "messy multicolored confetti, static unstructured white noise",
        ),
        cc0_search_queries=(
            "oscilloscope waveform screen glow dark",
            "analog synthesizer oscilloscope lissajous phosphor",
            "crt monitor vector waveform laboratory dark",
            "cathode ray tube green phosphor trace",
        ),
        recommended_genres=("jazz", "idm", "ambient", "hiphop"),
    ),
}

V3_TRAIN_STYLE_IDS: tuple[str, ...] = tuple(k for k, v in V3_STYLES.items() if v.split == "train")
V3_HOLDOUT_STYLE_IDS: tuple[str, ...] = tuple(k for k, v in V3_STYLES.items() if v.split == "holdout")
V3_ALL_STYLE_IDS: tuple[str, ...] = (*V3_TRAIN_STYLE_IDS, *V3_HOLDOUT_STYLE_IDS)
V3_ALL_STYLE_IDS: tuple[str, ...] = (*V3_TRAIN_STYLE_IDS, *V3_HOLDOUT_STYLE_IDS)


def get_v3_style(style_id: str) -> V3StyleSpec:
    if style_id not in V3_STYLES:
        raise KeyError(f"Unknown v3 style_id={style_id!r}; expected one of {list(V3_STYLES)}")
    return V3_STYLES[style_id]


# 32 musical timbre & instrumentation descriptors scored by LAION-CLAP Unfused
# so vision+text Inkling-2-Mini receives grounded acoustic timbre perception per section.
V3_CLAP_TIMBRE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("909_kick", "heavy punchy four-on-the-floor 909 techno bass drum kick"),
    ("sub_rumble", "deep dark sub-bass rumble and warehouse low-end pressure"),
    ("acid_303", "resonant squelching acid 303 analog synthesizer bassline filter sweep"),
    ("dub_delay", "hypnotic dub techno minor chord stab with cavernous tape delay echo"),
    ("industrial_metal", "harsh industrial metallic clang, distorted percussive machinery"),
    ("crisp_hihats", "fast crisp metallic 16th-note hi-hats and shaker percussion groove"),
    ("breakbeat_snare", "syncopated drum and bass jungle breakbeat with rapid snare rolls"),
    ("glitch_micro", "glitch IDM micro-percussion clicks, granular stutter, and modular blips"),
    ("ambient_pad", "lush warm ethereal evolving analog synthesizer ambient drone pad"),
    ("dark_drone", "ominous dark cinematic low drone and cavernous atmospheric tension"),
    ("acoustic_piano", "expressive solo acoustic piano chords and melancholic arpeggios"),
    ("electric_piano", "warm Rhodes electric piano jazz chords with smooth vibrato"),
    ("orchestral_strings", "sweeping orchestral bowed violin and cello string ensemble swell"),
    ("brass_horn", "warm jazz saxophone, trumpet, or brass horn solo improvisation"),
    ("acoustic_guitar", "plucked acoustic guitar or fingerpicked strings melody"),
    ("electric_guitar", "distorted or reverb-drenched electric guitar riff and shoegaze texture"),
    ("upright_bass", "warm plucked acoustic upright double bass walking jazz bassline"),
    ("hiphop_boom_bap", "dusty lo-fi hip-hop boom-bap drum beat with vinyl crackle"),
    ("trap_808", "booming sustained 808 sub-bass glide with crisp trap hi-hat triplets"),
    ("vocal_ethereal", "ethereal reverb-washed human singing voice or vocal chop texture"),
    ("vocal_rap", "rhythmic spoken word or hip-hop vocal cadence over beats"),
    ("modular_arp", "hypnotic fast modular synthesizer arpeggio sequence"),
    ("bell_mallet", "crystalline metallic bell, marimba, or kalimba harmonic chimes"),
    ("noise_riser", "building white noise filter sweep tension riser before a drop"),
    ("distorted_bass", "aggressive distorted reese bass or neurofunk bass growl"),
    ("minimal_click", "sparse hypnotic minimal techno click-and-pop micro groove"),
    ("tribal_perc", "polyrhythmic conga, bongo, and organic hand percussion groove"),
    ("organ_chord", "deep sustained Hammond organ or pipe organ harmonic swell"),
    ("tape_warmth", "analog cassette tape saturation, lo-fi wobble, and nostalgic hiss"),
    ("silky_reverb", "wide spacious hall reverb tail and shimmering harmonic decay"),
    ("staccato_pluck", "tight staccato muted synth pluck rhythmic pattern"),
    ("driving_tempo", "relentless high-energy peak-time club dancefloor momentum"),
)
