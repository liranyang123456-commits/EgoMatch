"""Derive the v4 framework figure from the v3 SVG: architecture only, no result numbers in the diagram."""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP")
src = (ROOT / "build_framework_v3_tpami.py").read_text(encoding="utf-8")

# the restored-correspondence thumbnail: EpiHDec-X output (server run qualitative_x), caption strip removed
q = np.asarray(Image.open(ROOT / "figures" / "qual_x" / "md" / "megadepth1500_0_r90_eloftr_deroll_model.png").convert("RGB"))
top = 0
for r in range(40):
    if q[r].mean() > 235:
        top = r + 1
assets = ROOT / "paper_tools" / "fw_assets"
assets.mkdir(exist_ok=True)
Image.fromarray(q[top + 1:]).save(assets / "matches_v4.png")

R = [
    ('ASSETS = ROOT / "egomatch_tip" / "figures" / "assets"',
     'ASSETS = ROOT / "egomatch_tip" / "figures" / "assets"\nASSETS_V4 = ROOT / "paper_tools" / "fw_assets"'),
    ('def uri(name: str) -> str:\n    return (ASSETS / name).resolve().as_uri()',
     'def uri(name: str) -> str:\n    p = ASSETS_V4 / name\n    return (p if p.exists() else ASSETS / name).resolve().as_uri()'),
    ("&#8212; single forward pass (~95 ms in bf16 on A100), depth-target-free, 22.4M trainable / 94.8M total parameters",
     "&#8212; one forward pass per image pair &#183; no depth targets &#183; no 2-D cost volume"),
    ("halves indoor roll error &amp; cuts dynamic VO drift 47&#215;", "roll gradients reach the encoder end to end"),
    ("FP32 no_grad &#183; analytical Jacobians (13&#215; faster)", "FP32 no_grad &#183; analytical Jacobians"),
    ("Why Matching-Native Decoupling Beats Foundation Warps:", "Prior handed to every frozen matcher:"),
    ("21&#215; faster than VGGT &#183; holds 61&#8211;71% at 180&#176; (vs. VGGT 11&#8211;16%)",
     "canonical roll &#183; epipolar geometry &#183; per-cell search distribution"),
    ("preserves non-rigid tissue motion (88.9% vs. SIFT 7.2% on rolled tissue)", "no matcher weight is modified"),
    ("6&#215; Cheaper", "Selected pass"),
    (">than 12-Rot<", ">2 matcher runs<"),
    (">100% HPatches<", ">(12 for search)<"),
    ("skips resampling on upright pairs (eliminates 0&#176; interpolation loss on</text>",
     "leaves <tspan class=\"math\">I</tspan><tspan baseline-shift=\"sub\" font-size=\"9\">B</tspan> untouched when the predicted roll is small,</text>"),
    ("Endoscopy &amp; HPatches while firing on 98%&#8211;100% of 60&#176;&#8211;180&#176; rolled pairs across MegaDepth, TUM, and Endoscopy).",
     "so near-upright pairs are not resampled."),
    ("Unifies neural cross-domain recall (wet tissue, wide 3-D) with exact SIFT/polar precision (planar facades, KITTI).",
     "Combines learned cross-domain roll estimates with exact classical alignment."),
    ("0&#176; pixels stay 100% untouched;", "no pixel is resampled;"),
    ("3.6-px probe: 27.5 &#8594; 42.9 AUC@5", "bias enters before the softmax"),
    ("(31/45 wins, sign-test p = 0.016)", ""),
    ("Improves coupled non-rigid endoscopy (SP+LG +98% rel., ELoFTR +2.9 AUC@5) &amp; natural laparoscopic twist.",
     "Rigidity weights flag moving objects and deforming tissue without discarding them."),
    ("Restored Correspondence Across Any Frozen Matcher (Zero Weight Updates)", "Frozen Matchers Served by One EpiHDec Checkpoint"),
    ("uri('matches.png')", "uri('matches_v4.png')"),
    ("Frozen EfficientLoFTR + EpiHDec (90&#176; Roll):", "Frozen EfficientLoFTR after EpiHDec de-rolling"),
    ("520 Inlier Matches &#183; 1.4&#176; Pose Error (vs. 85.8&#176; Plain)", "matches drawn in the original rolled coordinates"),
    ("12,159 Chained Video Links &#183; Zero Lost Trajectory Links", "(MegaDepth-1500 pair, 90&#176; roll)"),
    ("&#8226; SuperPoint + LightGlue (3.7 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">59.6%</tspan>)",
     "&#8226; SuperPoint / DISK / ALIKED + LightGlue"),
    ("&#8226; DISK + LG &amp; ALIKED + LG (4.9 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">60.7%</tspan>)",
     "&#8226; de-roll or cross-attention bias"),
    ("YFCC100M 60&#176;: 0.7% &#8594; 62.3% (Oracle 62.5%)", ""),
    ("&#8226; XFeat &amp; XFeat* (0.0 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">45.5%</tspan> MD)", "&#8226; XFeat, XFeat*"),
    ("&#8226; SIFT + MNN (22.8 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">41.2%</tspan> MD)", "&#8226; SIFT + mutual nearest neighbour"),
    ("&#8226; EfficientLoFTR (2.7 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">66.2%</tspan> MD)", "&#8226; EfficientLoFTR"),
    ("&#8226; YFCC100M 60&#176;: 0.0 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">73.9%</tspan> (<tspan class=\"math\">n</tspan>=945)",
     "&#8226; de-roll or coarse-logit bias"),
    ("&#8226; Endoscopy 60&#176;: 1.6 &#8594; 52.8% (p = 1.6e&#8722;41)", ""),
    ("&#8226; RoMa (0.0 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">70.9%</tspan> at 180&#176; MD)", "&#8226; RoMa, UFM-Base"),
    ("&#8226; UFM-Base (17.0 &#8594; <tspan font-weight=\"700\" fill=\"#059669\">36.7%</tspan> MD)", "&#8226; de-roll (input level)"),
    ("StereoMIS da Vinci 60&#176;: 4.34 &#8594; 5.03% (Oracle 5.19%)", ""),
    ("serves all 9 matchers &amp; 10 benchmarks out-of-the-box", "the same weights for every matcher and dataset"),
    ("Rigidity Weight   <tspan class=\"math\">w</tspan>", "Rigidity weight  <tspan class=\"math\">w</tspan>"),
    ("&#952;&#770; = 79.1&#176;</text>", "roll &#952;&#770;</text>"),
    ("c<tspan baseline-shift=\"sub\" font-size=\"8.5\">&#952;</tspan>=0.98, g=0.81</text>",
     "confidence c<tspan baseline-shift=\"sub\" font-size=\"8.5\">&#952;</tspan>, gate g</text>"),
    ("   &#8594;   down-weights moving people / deforming tissue in RANSAC</text>", "</text>"),
]
missing = []
for a, b in R:
    if a not in src:
        missing.append(a[:70])
    src = src.replace(a, b)
out = ROOT / "paper_tools" / "build_framework_v4.py"
out.write_text(src, encoding="utf-8")
print("missing:", missing)
