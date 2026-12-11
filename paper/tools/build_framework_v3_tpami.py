#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build IEEE TPAMI / TIP / Nature Machine Intelligence flagship vector architecture diagram
(figures/fig_framework.pdf) with 3-D isometric feature-volume schematics, explicit skip-connection
buses, dual read-out tap topology, epipolar-ray posterior callout, and 2-D anisotropic Mahalanobis
geometry diagram, rendered via headless Edge to 100% lossless vector PDF.
"""
import subprocess
from pathlib import Path
import fitz  # PyMuPDF

ROOT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP")
ASSETS = ROOT / "egomatch_tip" / "figures" / "assets"
FIG_DIR = ROOT / "figures"

def uri(name: str) -> str:
    return (ASSETS / name).resolve().as_uri()

W_PX, H_PX = 2320, 1280

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  @page {{ size: {W_PX}px {H_PX}px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W_PX}px; height: {H_PX}px; background: #ffffff;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .math {{ font-family: "Times New Roman", Georgia, serif; font-style: italic; }}
  .mathb {{ font-family: "Times New Roman", Georgia, serif; font-weight: 700; }}
</style>
</head>
<body>
<svg width="{W_PX}" height="{H_PX}" viewBox="0 0 {W_PX} {H_PX}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Crisp arrowheads -->
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M0,1 L9.4,5 L0,9 L2.2,5 z" fill="#334155"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M0,1 L9.4,5 L0,9 L2.2,5 z" fill="#2563eb"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto-start-reverse">
      <path d="M0,1 L9.4,5 L0,9 L2.2,5 z" fill="#0d9488"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M0,1 L9.4,5 L0,9 L2.2,5 z" fill="#d97706"/>
    </marker>

    <!-- Soft elevation shadow -->
    <filter id="card-sh" x="-3%" y="-3%" width="106%" height="108%">
      <feDropShadow dx="0" dy="2.5" stdDeviation="3.5" flood-color="#0f172a" flood-opacity="0.065"/>
    </filter>

    <!-- Academic gradients -->
    <linearGradient id="hdr-navy" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e3a5f"/>
    </linearGradient>
    <linearGradient id="hdr-teal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#064e3b"/><stop offset="100%" stop-color="#0f766e"/>
    </linearGradient>
    <linearGradient id="ice-slab" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#eff6ff"/><stop offset="100%" stop-color="#bfdbfe"/>
    </linearGradient>
    <linearGradient id="teal-slab" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ccfbf1"/><stop offset="100%" stop-color="#5eead4"/>
    </linearGradient>
    <linearGradient id="cnn-slab" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#e0e7ff"/><stop offset="100%" stop-color="#c7d2fe"/>
    </linearGradient>
    <linearGradient id="prior-bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#f0fdf4"/><stop offset="100%" stop-color="#dcfce7"/>
    </linearGradient>

    <!-- Reusable Frozen Snowflake Symbol -->
    <g id="snowflake" stroke="#2563eb" stroke-width="1.8" stroke-linecap="round">
      <line x1="0" y1="-8.5" x2="0" y2="8.5"/>
      <line x1="-7.4" y1="-4.2" x2="7.4" y2="4.2"/>
      <line x1="7.4" y1="-4.2" x2="-7.4" y2="4.2"/>
      <path d="M-2.5,-6.2 L0,-8.5 L2.5,-6.2 M-2.5,6.2 L0,8.5 L2.5,6.2" fill="none" stroke-width="1.4"/>
    </g>
    <!-- Trainable Flame / Spark Symbol -->
    <g id="trainable-dot">
      <circle cx="0" cy="0" r="6.5" fill="#10b981"/>
      <circle cx="0" cy="0" r="3.0" fill="#ffffff"/>
    </g>
  </defs>

  <rect width="{W_PX}" height="{H_PX}" fill="#ffffff"/>

  <!-- ======================================================================================== -->
  <!-- TIER A BANNER: EpiHDec (Single-Pass Depth-Free Matching-Native Ego-Motion Decoupler)      -->
  <!-- ======================================================================================== -->
  <rect x="30" y="18" width="38" height="34" rx="8" fill="#0f172a"/>
  <text x="49" y="42" font-size="23" font-weight="800" fill="#ffffff" text-anchor="middle">a</text>
  <text x="80" y="41" font-size="21" font-weight="700" fill="#0f172a">EpiHDec: Matching-Native Ego-Motion Decoupling</text>
  <text x="588" y="41" font-size="17" fill="#475569">&#8212; single forward pass (~95 ms in bf16 on A100), depth-target-free, 22.4M trainable / 94.8M total parameters</text>
  <!-- Legend Pills Top-Right -->
  <g transform="translate(1815,20)">
    <rect x="0" y="0" width="228" height="32" rx="16" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3"/>
    <use href="#snowflake" x="22" y="16" transform="scale(0.85)"/><text x="122" y="21" font-size="14.5" font-weight="600" fill="#1e40af" text-anchor="middle">Frozen Pre-Trained Weights</text>
    <rect x="240" y="0" width="234" height="32" rx="16" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.3"/>
    <use href="#trainable-dot" x="258" y="16"/><text x="364" y="21" font-size="14.5" font-weight="600" fill="#065f46" text-anchor="middle">Trainable EpiHDec (22.4M)</text>
  </g>
  <line x1="30" y1="62" x2="2290" y2="62" stroke="#cbd5e1" stroke-width="1.6"/>

  <!-- ================= STAGE 1: INPUT CANVAS (x=30..254, w=224) ================= -->
  <g transform="translate(30,78)" filter="url(#card-sh)">
    <rect x="0" y="0" width="224" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="224" height="38" rx="14" fill="url(#hdr-navy)"/>
    <rect x="0" y="24" width="224" height="14" fill="url(#hdr-navy)"/>
    <text x="112" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">1. Aspect Canvas</text>

    <!-- Image A -->
    <image href="{uri('imgA.png')}" x="20" y="52" width="184" height="162" preserveAspectRatio="xMidYMid slice"/>
    <rect x="20" y="52" width="184" height="162" fill="none" stroke="#64748b" stroke-width="1.5"/>
    <rect x="26" y="58" width="44" height="24" rx="4" fill="#0f172a" opacity="0.82"/>
    <text x="48" y="75" font-size="15.5" fill="#ffffff" text-anchor="middle"><tspan class="math" font-weight="700">I</tspan><tspan baseline-shift="sub" font-size="10.5">A</tspan></text>
    <text x="198" y="207" font-size="12.5" fill="#f8fafc" font-weight="600" text-anchor="end">512&#215;640 + mask V<tspan baseline-shift="sub" font-size="9">A</tspan></text>

    <!-- Image B with principal point c_B and roll arc -->
    <image href="{uri('imgB.png')}" x="20" y="228" width="184" height="162" preserveAspectRatio="xMidYMid slice"/>
    <rect x="20" y="228" width="184" height="162" fill="none" stroke="#dc2626" stroke-width="1.8"/>
    <rect x="26" y="234" width="106" height="24" rx="4" fill="#991b1b" opacity="0.88"/>
    <text x="79" y="251" font-size="14.5" font-weight="700" fill="#ffffff" text-anchor="middle"><tspan class="math">I</tspan><tspan baseline-shift="sub" font-size="10">B</tspan> (90&#176; roll)</text>
    <!-- Principal point crosshair + circular roll arrow -->
    <g transform="translate(112,309)">
      <circle cx="0" cy="0" r="26" fill="none" stroke="#fde047" stroke-width="2" stroke-dasharray="4 3"/>
      <path d="M 0,-26 A 26,26 0 0,1 26,0" fill="none" stroke="#fde047" stroke-width="2.6"/>
      <polygon points="26,4 21,-4 31,-4" fill="#fde047"/>
      <line x1="-6" y1="0" x2="6" y2="0" stroke="#ffffff" stroke-width="1.6"/>
      <line x1="0" y1="-6" x2="0" y2="6" stroke="#ffffff" stroke-width="1.6"/>
      <text x="0" y="17" font-size="12.5" font-weight="700" fill="#fef08a" text-anchor="middle">c<tspan baseline-shift="sub" font-size="9">B</tspan></text>
    </g>

    <!-- Intrinsics card -->
    <rect x="16" y="404" width="192" height="72" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>
    <text x="112" y="427" font-size="15" font-weight="700" fill="#1e293b" text-anchor="middle">Intrinsics (<tspan class="mathb">K</tspan><tspan baseline-shift="sub" font-size="10">A</tspan>, <tspan class="mathb">K</tspan><tspan baseline-shift="sub" font-size="10">B</tspan>)</text>
    <text x="112" y="447" font-size="13" fill="#475569" text-anchor="middle">calibrated pinhole or</text>
    <text x="112" y="464" font-size="13" fill="#64748b" text-anchor="middle">default <tspan class="math">f</tspan> = max(<tspan class="math">H, W</tspan>)</text>
  </g>

  <line x1="256" y1="312" x2="286" y2="312" stroke="#334155" stroke-width="2.6" marker-end="url(#arr-slate)"/>

  <!-- ================= STAGE 2: HYBRID GRID-ALIGNED ENCODER (x=290..630, w=340) ================= -->
  <g transform="translate(290,78)" filter="url(#card-sh)">
    <rect x="0" y="0" width="340" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="340" height="38" rx="14" fill="url(#hdr-navy)"/>
    <rect x="0" y="24" width="340" height="14" fill="url(#hdr-navy)"/>
    <text x="170" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">2. Siamese Hybrid Grid Encoder</text>

    <!-- Upper Pathway: Grid-Aligned DINOv2-B 3D Isometric Slabs -->
    <rect x="14" y="50" width="312" height="178" rx="10" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.4"/>
    <text x="26" y="71" font-size="14.5" font-weight="700" fill="#1e3a8a">Semantic Stream: Grid-Aligned ViT-B/14</text>
    <use href="#snowflake" x="306" y="66" transform="scale(0.95)"/>

    <!-- Patch grid thumbnail -->
    <image href="{uri('imgA.png')}" x="24" y="84" width="78" height="78" preserveAspectRatio="xMidYMid slice"/>
    <g stroke="#2563eb" stroke-width="1.1" opacity="0.85">
      <line x1="24" y1="103.5" x2="102" y2="103.5"/><line x1="24" y1="123" x2="102" y2="123"/><line x1="24" y1="142.5" x2="102" y2="142.5"/>
      <line x1="43.5" y1="84" x2="43.5" y2="162"/><line x1="63" y1="84" x2="63" y2="162"/><line x1="82.5" y1="84" x2="82.5" y2="162"/>
    </g>
    <rect x="24" y="84" width="78" height="78" fill="none" stroke="#1d4ed8" stroke-width="1.4"/>
    <text x="63" y="178" font-size="12" fill="#475569" text-anchor="middle">resize 14(<tspan class="math">h</tspan><tspan baseline-shift="sub" font-size="9">16</tspan>,<tspan class="math">w</tspan><tspan baseline-shift="sub" font-size="9">16</tspan>)</text>
    <text x="63" y="194" font-size="11.5" fill="#0d9488" font-weight="600" text-anchor="middle">1:1 cell-aligned</text>

    <line x1="106" y1="123" x2="126" y2="123" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

    <!-- Isometric 3D ViT blocks: 4 icy slabs (blocks 0-9 frozen) + 2 emerald slabs (blocks 10-11 tuned) -->
    <g transform="translate(134,82)">
      <!-- Frozen slabs -->
      <rect x="0"  y="10" width="18" height="68" rx="3" fill="url(#ice-slab)" stroke="#60a5fa" stroke-width="1.2"/>
      <rect x="22" y="10" width="18" height="68" rx="3" fill="url(#ice-slab)" stroke="#60a5fa" stroke-width="1.2"/>
      <rect x="44" y="10" width="18" height="68" rx="3" fill="url(#ice-slab)" stroke="#60a5fa" stroke-width="1.2"/>
      <rect x="66" y="10" width="18" height="68" rx="3" fill="url(#ice-slab)" stroke="#60a5fa" stroke-width="1.2"/>
      <text x="42" y="95" font-size="12" font-weight="600" fill="#1e40af" text-anchor="middle">Blocks 0&#8211;9 (no_grad)</text>
      <!-- Trainable top 2 blocks -->
      <rect x="94"  y="6" width="22" height="76" rx="4" fill="url(#teal-slab)" stroke="#0d9488" stroke-width="1.6"/>
      <rect x="120" y="6" width="22" height="76" rx="4" fill="url(#teal-slab)" stroke="#0d9488" stroke-width="1.6"/>
      <use href="#trainable-dot" x="118" y="-2"/>
      <text x="118" y="95" font-size="12" font-weight="700" fill="#065f46" text-anchor="middle">Top-2 (0.1&#215; lr)</text>
      <text x="72" y="114" font-size="12" fill="#64748b" text-anchor="middle">768-D semantic tokens (<tspan class="math">h</tspan><tspan baseline-shift="sub" font-size="9">16</tspan>&#215;<tspan class="math">w</tspan><tspan baseline-shift="sub" font-size="9">16</tspan>)</text>
    </g>

    <!-- Lower Pathway: 3-Stage Local Residual CNN Pyramid -->
    <rect x="14" y="238" width="312" height="162" rx="10" fill="#ffffff" stroke="#c7d2fe" stroke-width="1.4"/>
    <use href="#trainable-dot" x="28" y="256"/>
    <text x="42" y="261" font-size="14.5" font-weight="700" fill="#312e81">Local CNN Stem (1.9M, GroupNorm+GELU)</text>

    <!-- 3D Pyramid Feature Volumes -->
    <g transform="translate(26,274)">
      <!-- 1/4 volume -->
      <polygon points="0,72 68,72 80,60 12,60" fill="#e0e7ff" stroke="#6366f1" stroke-width="1.1"/>
      <rect x="0" y="16" width="68" height="56" rx="3" fill="url(#cnn-slab)" stroke="#6366f1" stroke-width="1.3"/>
      <text x="34" y="42" font-size="13" font-weight="700" fill="#1e1b4b" text-anchor="middle">1/4</text>
      <text x="34" y="59" font-size="11.5" fill="#3730a3" text-anchor="middle">64 ch</text>

      <line x1="72" y1="44" x2="96" y2="44" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-slate)"/>

      <!-- 1/8 volume (with skip tap!) -->
      <rect x="100" y="22" width="76" height="46" rx="3" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.6"/>
      <text x="138" y="43" font-size="13" font-weight="700" fill="#065f46" text-anchor="middle">1/8</text>
      <text x="138" y="59" font-size="11.5" font-weight="600" fill="#0f766e" text-anchor="middle">128 ch (F<tspan baseline-shift="sub" font-size="8.5">8</tspan>)</text>

      <line x1="180" y1="44" x2="204" y2="44" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#arr-slate)"/>

      <!-- 1/16 volume -->
      <rect x="208" y="27" width="78" height="36" rx="3" fill="url(#cnn-slab)" stroke="#6366f1" stroke-width="1.4"/>
      <text x="247" y="43" font-size="13" font-weight="700" fill="#1e1b4b" text-anchor="middle">1/16</text>
      <text x="247" y="57" font-size="11.5" fill="#3730a3" text-anchor="middle">192 ch</text>

      <text x="138" y="108" font-size="12" fill="#0f766e" font-weight="600" text-anchor="middle">&#8595; skip bus F<tspan baseline-shift="sub" font-size="9">8</tspan><tspan baseline-shift="super" font-size="9">A,B</tspan> to 1/8 epipolar-ray sweep</text>
    </g>

    <!-- 1x1 Fusion Bar -->
    <rect x="14" y="410" width="312" height="66" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.6"/>
    <text x="170" y="435" font-size="15.5" font-weight="700" fill="#064e3b" text-anchor="middle">&#8853; Concat [768 + 192] &#8594; 1&#215;1 Conv&#8211;GN&#8211;GELU</text>
    <text x="170" y="458" font-size="13.5" fill="#047857" text-anchor="middle">Fused 1/16 Grid <tspan class="mathb">F</tspan><tspan baseline-shift="sub" font-size="10">16</tspan><tspan baseline-shift="super" font-size="10">A</tspan>, <tspan class="mathb">F</tspan><tspan baseline-shift="sub" font-size="10">16</tspan><tspan baseline-shift="super" font-size="10">B</tspan> &#8712; &#8477;<tspan baseline-shift="super" font-size="10">256&#215;32&#215;40</tspan> (<tspan class="math">L</tspan>=1,280)</text>
  </g>

  <!-- Skip connection bus F_8 routed cleanly along y=586 from Stage 2 to Stage 5! -->
  <path d="M 454 478 L 454 584 L 1545 584 L 1545 570" fill="none" stroke="#0d9488" stroke-width="2.2" stroke-dasharray="7 4" marker-end="url(#arr-teal)"/>
  <rect x="910" y="572" width="250" height="22" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.1"/>
  <text x="1035" y="588" font-size="13" font-weight="700" fill="#0f766e" text-anchor="middle">1/8 High-Res Feature Bus (F<tspan baseline-shift="sub" font-size="9">8</tspan><tspan baseline-shift="super" font-size="9">A</tspan>, F<tspan baseline-shift="sub" font-size="9">8</tspan><tspan baseline-shift="super" font-size="9">B</tspan>)</text>

  <line x1="632" y1="312" x2="662" y2="312" stroke="#334155" stroke-width="2.6" marker-end="url(#arr-slate)"/>

  <!-- ================= STAGE 3: 2-D RoPE ASSOCIATION & READ-OUT (x=666..1026, w=360) ================= -->
  <g transform="translate(666,78)" filter="url(#card-sh)">
    <rect x="0" y="0" width="360" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="360" height="38" rx="14" fill="url(#hdr-navy)"/>
    <rect x="0" y="24" width="360" height="14" fill="url(#hdr-navy)"/>
    <text x="180" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">3. 2-D RoPE Matcher &amp; Read-Out</text>

    <!-- Transformer Block x4 Schematic -->
    <rect x="14" y="50" width="332" height="172" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
    <text x="26" y="71" font-size="14.5" font-weight="700" fill="#0f172a">4&#215; Association Blocks</text>
    <text x="334" y="71" font-size="12.5" font-weight="600" fill="#0d9488" text-anchor="end">relative 2-D RoPE</text>

    <!-- Inside block diagram -->
    <g transform="translate(24,82)">
      <rect x="0" y="0" width="196" height="32" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3"/>
      <text x="98" y="21" font-size="13" font-weight="700" fill="#1e3a8a" text-anchor="middle">Intra-View Self-Attn (2-D RoPE)</text>

      <rect x="0" y="40" width="196" height="32" rx="6" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.3"/>
      <text x="98" y="61" font-size="13" font-weight="700" fill="#065f46" text-anchor="middle">Bidirectional Cross-Attn (A &#8596; B)</text>

      <rect x="0" y="80" width="196" height="32" rx="6" fill="#fef3c7" stroke="#fcd34d" stroke-width="1.3"/>
      <text x="98" y="101" font-size="13" font-weight="700" fill="#92400e" text-anchor="middle">Geo-Query Attn: g &#8592; [A; B]</text>

      <!-- Right side: Geometry Query Token g & Circular 72-bin polar histogram -->
      <rect x="212" y="2" width="100" height="110" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.4"/>
      <polygon points="262,12 274,24 262,36 250,24" fill="#f59e0b"/>
      <text x="262" y="51" font-size="13" font-weight="700" fill="#78350f" text-anchor="middle">Token <tspan class="mathb">g</tspan></text>
      <text x="262" y="69" font-size="11.5" fill="#92400e" text-anchor="middle">6-D seed <tspan class="mathb">R</tspan><tspan baseline-shift="sub" font-size="8.5">0</tspan>, <tspan class="mathb">u</tspan><tspan baseline-shift="sub" font-size="8.5">0</tspan></text>
      <text x="262" y="86" font-size="11.5" font-weight="700" fill="#b45309" text-anchor="middle">72-bin roll <tspan class="math">&#8467;</tspan><tspan baseline-shift="sub" font-size="8.5">&#952;</tspan></text>
      <text x="262" y="102" font-size="11" fill="#78350f" text-anchor="middle">+ scale &#961;<tspan baseline-shift="sub" font-size="8.5">max</tspan>, &#946;</text>
    </g>

    <!-- Dual Read-Out Topology Comparison Box -->
    <rect x="14" y="232" width="332" height="106" rx="10" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.6"/>
    <text x="26" y="254" font-size="14.5" font-weight="700" fill="#064e3b">Coarse Read-Out Topology (Key Finding):</text>
    <!-- Path L -->
    <line x1="28" y1="274" x2="68" y2="274" stroke="#64748b" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#arr-slate)"/>
    <text x="76" y="279" font-size="13" fill="#475569"><tspan font-weight="700" fill="#334155">EpiHDec-L</tspan>: pre-attn conv + detached <tspan class="mathb">g</tspan></text>
    <!-- Path X -->
    <line x1="28" y1="302" x2="68" y2="302" stroke="#0d9488" stroke-width="2.8" marker-end="url(#arr-teal)"/>
    <text x="76" y="307" font-size="13.5" fill="#065f46"><tspan font-weight="700">EpiHDec-X</tspan>: post-attn end-to-end co-trained</text>
    <text x="76" y="327" font-size="12" fill="#047857" font-weight="600">halves indoor roll error &amp; cuts dynamic VO drift 47&#215;</text>

    <!-- Dual Softmax + 3x3 Local Window + Rigidity -->
    <rect x="14" y="348" width="332" height="128" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
    <!-- Matrix graphic -->
    <g transform="translate(26,362)">
      <rect x="0" y="0" width="84" height="84" rx="5" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2"/>
      <g fill="#2563eb">
        <rect x="8"  y="8"  width="15" height="15" rx="2" opacity="0.16"/><rect x="26" y="8"  width="15" height="15" rx="2" opacity="0.88"/><rect x="44" y="8"  width="15" height="15" rx="2" opacity="0.22"/><rect x="62" y="8"  width="14" height="15" rx="2" opacity="0.08"/>
        <rect x="8"  y="26" width="15" height="15" rx="2" opacity="0.20"/><rect x="26" y="26" width="15" height="15" rx="2" opacity="0.30"/><rect x="44" y="26" width="15" height="15" rx="2" opacity="0.94"/><rect x="62" y="26" width="14" height="15" rx="2" opacity="0.24"/>
        <rect x="8"  y="44" width="15" height="15" rx="2" opacity="0.82"/><rect x="26" y="44" width="15" height="15" rx="2" opacity="0.18"/><rect x="44" y="44" width="15" height="15" rx="2" opacity="0.26"/><rect x="62" y="44" width="14" height="15" rx="2" opacity="0.12"/>
        <rect x="8"  y="62" width="15" height="14" rx="2" opacity="0.08"/><rect x="26" y="62" width="15" height="14" rx="2" opacity="0.12"/><rect x="44" y="62" width="15" height="14" rx="2" opacity="0.22"/><rect x="62" y="62" width="14" height="14" rx="2" opacity="0.86"/>
      </g>
      <!-- Highlight 3x3 local window -->
      <rect x="24" y="24" width="54" height="54" fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="3 2"/>
      <text x="42" y="102" font-size="11.5" font-weight="600" fill="#dc2626" text-anchor="middle">3&#215;3 window</text>
    </g>
    <g transform="translate(124,366)">
      <text x="0" y="16" font-size="14.5" font-weight="700" fill="#0f172a">Dual-Softmax (<tspan class="math">&#964;</tspan> = 0.1)</text>
      <text x="0" y="38" font-size="13" fill="#334155">&#8226; Local 3&#215;3 sub-cell argmax <tspan class="mathb">p&#770;</tspan><tspan baseline-shift="sub" font-size="9">B,i</tspan></text>
      <text x="0" y="59" font-size="13" fill="#334155">&#8226; Static rigidity <tspan class="math">s&#770;</tspan><tspan baseline-shift="sub" font-size="9">i</tspan> = <tspan class="math">&#963;</tspan>(<tspan class="mathb">w</tspan><tspan baseline-shift="sub" font-size="9">s</tspan><tspan baseline-shift="super" font-size="9">&#8868;</tspan><tspan class="mathb">a</tspan><tspan baseline-shift="sub" font-size="9">i</tspan>)</text>
      <text x="0" y="80" font-size="13" font-weight="600" fill="#0f766e">&#8226; Top-1,024 static matches</text>
      <text x="0" y="98" font-size="12.5" fill="#64748b">weighted by <tspan class="math">w</tspan><tspan baseline-shift="sub" font-size="9">i</tspan> = <tspan class="math">m</tspan><tspan baseline-shift="sub" font-size="9">i</tspan> &#183; <tspan class="math">s&#770;</tspan><tspan baseline-shift="sub" font-size="9">i</tspan></text>
    </g>
  </g>

  <line x1="1028" y1="312" x2="1058" y2="312" stroke="#334155" stroke-width="2.6" marker-end="url(#arr-slate)"/>

  <!-- ================= STAGE 4: CLOSED-FORM DUAL GEOMETRY (x=1062..1366, w=304) ================= -->
  <g transform="translate(1062,78)" filter="url(#card-sh)">
    <rect x="0" y="0" width="304" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="304" height="38" rx="14" fill="url(#hdr-navy)"/>
    <rect x="0" y="24" width="304" height="14" fill="url(#hdr-navy)"/>
    <text x="152" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">4. Closed-Form Dual Solvers</text>

    <text x="152" y="58" font-size="12.5" font-weight="600" fill="#475569" text-anchor="middle">FP32 no_grad &#183; analytical Jacobians (13&#215; faster)</text>

    <!-- Parallel Branch 1: Dominant Homography H -->
    <rect x="14" y="70" width="276" height="118" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.4"/>
    <!-- Perspective plane icon -->
    <polygon points="28,158 76,144 84,96 36,106" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
    <line x1="32" y1="132" x2="80" y2="120" stroke="#3b82f6" stroke-width="1"/>
    <line x1="56" y1="101" x2="52" y2="151" stroke="#3b82f6" stroke-width="1"/>
    <g transform="translate(96,88)">
      <text x="0" y="14" font-size="14.5" font-weight="700" fill="#1e3a8a">Dominant Homography <tspan class="mathb">H</tspan></text>
      <text x="0" y="35" font-size="12.5" fill="#334155">Hartley DLT + 4-step Symm. LM</text>
      <text x="0" y="54" font-size="12.5" fill="#475569">adjugate Jacobian + fold guard</text>
      <text x="0" y="73" font-size="12" font-weight="600" fill="#2563eb">exact on planes &amp; pure rotation (<tspan class="math">c</tspan><tspan baseline-shift="sub" font-size="9">H</tspan>)</text>
    </g>

    <!-- Parallel Branch 2: 94-Seed 5-DoF Sampson LM Essential E -->
    <rect x="14" y="198" width="276" height="164" rx="10" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.5"/>
    <!-- Epipolar two-camera frustum icon -->
    <g transform="translate(24,226)" stroke="#065f46" fill="none" stroke-width="1.6">
      <polygon points="4,52 4,12 34,23 34,41" fill="#d1fae5"/>
      <polygon points="68,52 68,12 38,23 38,41" fill="#dbeafe" stroke="#1e40af"/>
      <circle cx="36" cy="4" r="3.5" fill="#dc2626" stroke="none"/>
      <line x1="8" y1="22" x2="36" y2="4" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="2 2"/>
      <line x1="64" y1="22" x2="36" y2="4" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="2 2"/>
      <text x="36" y="72" font-size="11.5" font-weight="700" fill="#065f46" stroke="none" text-anchor="middle">5-DoF <tspan class="mathb">E</tspan></text>
    </g>
    <g transform="translate(100,214)">
      <text x="0" y="14" font-size="14.5" font-weight="700" fill="#064e3b">Essential <tspan class="mathb">E</tspan> = [<tspan class="mathb">u</tspan>]<tspan baseline-shift="sub" font-size="10">&#215;</tspan><tspan class="mathb">R</tspan></text>
      <text x="0" y="35" font-size="12.5" font-weight="600" fill="#0f766e">94 Parallel Seeds &#215; 4 LM Steps:</text>
      <text x="0" y="54" font-size="12" fill="#334155">&#8226; 88 folded (<tspan class="mathb">R</tspan><tspan baseline-shift="sub" font-size="8.5">0</tspan>, <tspan class="mathb">R</tspan><tspan baseline-shift="sub" font-size="8.5">H</tspan> &#215; 8 dirs)</text>
      <text x="0" y="72" font-size="12" fill="#334155">&#8226; 2 IRLS Hartley 8-pt seeds</text>
      <text x="0" y="90" font-size="12" fill="#334155">&#8226; 4 of 384 minimal 8-pt sets</text>
      <text x="0" y="110" font-size="12" font-weight="700" fill="#047857">selected by inliers <tspan class="math">c</tspan><tspan baseline-shift="sub" font-size="8.5">E</tspan> &#215; cheirality</text>
      <text x="0" y="128" font-size="11.5" fill="#64748b">&#8594; <tspan class="mathb">F</tspan>, <tspan class="mathb">H</tspan><tspan baseline-shift="sub" font-size="8.5">&#8734;</tspan> = <tspan class="mathb">K</tspan><tspan baseline-shift="sub" font-size="8.5">B</tspan><tspan class="mathb">R</tspan><tspan class="mathb">K</tspan><tspan baseline-shift="sub" font-size="8.5">A</tspan><tspan baseline-shift="super" font-size="8.5">&#8722;1</tspan>, epipole <tspan class="mathb">e</tspan><tspan baseline-shift="sub" font-size="8.5">B</tspan></text>
    </g>

    <!-- Covariance & Reliability Gate -->
    <rect x="14" y="372" width="276" height="104" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5"/>
    <!-- 5x5 covariance matrix icon -->
    <g transform="translate(26,388)">
      <rect x="0" y="0" width="58" height="58" rx="4" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>
      <line x1="6" y1="6" x2="52" y2="52" stroke="#d97706" stroke-width="4" stroke-linecap="round"/>
      <line x1="16" y1="6" x2="52" y2="42" stroke="#f59e0b" stroke-width="3" opacity="0.55" stroke-linecap="round"/>
      <line x1="6" y1="16" x2="42" y2="52" stroke="#f59e0b" stroke-width="3" opacity="0.55" stroke-linecap="round"/>
      <text x="29" y="74" font-size="11.5" font-weight="700" fill="#92400e" text-anchor="middle">&#931;<tspan baseline-shift="sub" font-size="8.5">5</tspan> (5&#215;5)</text>
    </g>
    <g transform="translate(96,388)">
      <text x="0" y="14" font-size="14" font-weight="700" fill="#78350f">Covariance Gate <tspan class="math">g</tspan> &#8712; [0, 1]</text>
      <text x="0" y="35" font-size="12.5" fill="#92400e"><tspan class="math">&#931;</tspan><tspan baseline-shift="sub" font-size="8.5">5</tspan> = (<tspan class="mathb">J</tspan><tspan baseline-shift="sub" font-size="8.5">w</tspan><tspan baseline-shift="super" font-size="8.5">&#8868;</tspan><tspan class="mathb">J</tspan><tspan baseline-shift="sub" font-size="8.5">w</tspan>)<tspan baseline-shift="super" font-size="8.5">&#8722;1</tspan><tspan class="math">&#963;&#770;</tspan><tspan baseline-shift="sub" font-size="8.5">S</tspan><tspan baseline-shift="super" font-size="8.5">2</tspan> &#8594; rot std <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="8.5">R</tspan></text>
      <text x="0" y="55" font-size="12" fill="#78350f"><tspan class="math">g</tspan> = min(1, max(<tspan class="math">c</tspan><tspan baseline-shift="sub" font-size="8.5">H</tspan>,<tspan class="math">c</tspan><tspan baseline-shift="sub" font-size="8.5">E</tspan>)/0.45)&#183;<tspan class="math">&#963;</tspan>((10&#176;&#8722;<tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="8.5">R</tspan>)/5&#176;)</text>
      <text x="0" y="74" font-size="11.5" font-weight="600" fill="#b45309">auto-off when pose is ambiguous</text>
    </g>
  </g>

  <line x1="1368" y1="312" x2="1398" y2="312" stroke="#334155" stroke-width="2.6" marker-end="url(#arr-slate)"/>

  <!-- ================= STAGE 5: 1-D EPIPOLAR-RAY SWEEP (x=1402..1756, w=354) ================= -->
  <g transform="translate(1402,78)" filter="url(#card-sh)">
    <rect x="0" y="0" width="354" height="492" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="354" height="38" rx="14" fill="url(#hdr-navy)"/>
    <rect x="0" y="24" width="354" height="14" fill="url(#hdr-navy)"/>
    <text x="177" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">5. 1-D Epipolar-Ray Sweep (1/8)</text>

    <!-- Actual model output ellipses on I_B -->
    <image href="{uri('imgB.png')}" x="20" y="50" width="212" height="212" preserveAspectRatio="xMidYMid slice"/>
    <image href="{uri('overlay.png')}" x="20" y="50" width="212" height="212" preserveAspectRatio="xMidYMid slice"/>
    <rect x="20" y="50" width="212" height="212" fill="none" stroke="#0d9488" stroke-width="1.8"/>
    <rect x="26" y="56" width="198" height="22" rx="4" fill="#0f172a" opacity="0.76"/>
    <text x="125" y="72" font-size="12" font-weight="600" fill="#5eead4" text-anchor="middle">actual predicted search ellipses on I<tspan baseline-shift="sub" font-size="8.5">B</tspan></text>

    <!-- Right side: 1-D Ray Hypothesis Posterior Schematic -->
    <rect x="242" y="50" width="98" height="212" rx="9" fill="#ffffff" stroke="#99f6e4" stroke-width="1.4"/>
    <text x="291" y="70" font-size="12.5" font-weight="700" fill="#065f46" text-anchor="middle">K=17 Ray</text>
    <text x="291" y="85" font-size="11.5" fill="#0f766e" text-anchor="middle">Hypotheses</text>
    <!-- Vertical ray with 9 visible dots + posterior bell curve -->
    <g transform="translate(264,98)">
      <line x1="12" y1="8" x2="12" y2="146" stroke="#0d9488" stroke-width="2"/>
      <circle cx="12" cy="12" r="4" fill="#2563eb"/><text x="22" y="16" font-size="10.5" fill="#1e40af" font-weight="600">q<tspan baseline-shift="sub" font-size="8">0</tspan>(H)</text>
      <circle cx="12" cy="30" r="2.8" fill="#0d9488"/>
      <circle cx="12" cy="46" r="2.8" fill="#0d9488"/>
      <circle cx="12" cy="64" r="3.2" fill="#0d9488"/>
      <circle cx="12" cy="82" r="4.8" fill="#dc2626"/><text x="48" y="86" font-size="11" fill="#dc2626" font-weight="700">q&#770;</text>
      <circle cx="12" cy="100" r="3.2" fill="#0d9488"/>
      <circle cx="12" cy="118" r="2.8" fill="#0d9488"/>
      <circle cx="12" cy="140" r="3.5" fill="#d97706"/><text x="22" y="144" font-size="10.5" fill="#b45309" font-weight="600">e<tspan baseline-shift="sub" font-size="8">B</tspan></text>
      <!-- 1D Posterior curve -->
      <path d="M 14,34 C 16,55 44,68 44,82 C 44,96 16,108 14,128" fill="#fecaca" fill-opacity="0.55" stroke="#dc2626" stroke-width="1.6"/>
    </g>

    <!-- Ray Equations & Moments -->
    <rect x="14" y="274" width="326" height="202" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
    <text x="177" y="298" font-size="14.5" font-weight="700" fill="#0f172a" text-anchor="middle">1-D Inverse-Depth Parallax Search (No 2-D Cost Vol.)</text>
    <rect x="26" y="310" width="302" height="38" rx="6" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.2"/>
    <text x="177" y="335" font-size="14.5" font-weight="700" fill="#064e3b" text-anchor="middle"><tspan class="mathb">q</tspan>(<tspan class="math">&#961;</tspan><tspan baseline-shift="sub" font-size="9.5">k</tspan>) &#8764; <tspan class="mathb">H</tspan><tspan baseline-shift="sub" font-size="9.5">&#8734;</tspan><tspan class="mathb">p&#771;</tspan> / (<tspan class="mathb">H</tspan><tspan baseline-shift="sub" font-size="9.5">&#8734;</tspan><tspan class="mathb">p&#771;</tspan>)<tspan baseline-shift="sub" font-size="9.5">z</tspan> + <tspan class="math">&#961;</tspan><tspan baseline-shift="sub" font-size="9.5">k</tspan><tspan class="mathb">e</tspan><tspan baseline-shift="sub" font-size="9.5">B</tspan>,   <tspan class="math">&#960;</tspan><tspan baseline-shift="sub" font-size="9.5">k</tspan> = softmax(<tspan class="math">z</tspan><tspan baseline-shift="sub" font-size="9.5">k</tspan> + 4<tspan class="math">s</tspan><tspan baseline-shift="sub" font-size="9.5">k</tspan>)</text>
    <text x="28" y="372" font-size="13" fill="#334155">&#8226; Rigid target <tspan class="mathb">q&#770;</tspan> = &#931;<tspan baseline-shift="sub" font-size="9">k</tspan> <tspan class="math">&#960;</tspan><tspan baseline-shift="sub" font-size="9">k</tspan><tspan class="mathb">q</tspan><tspan baseline-shift="sub" font-size="9">k</tspan> &amp; spread <tspan class="math">V</tspan> = &#931;<tspan baseline-shift="sub" font-size="9">k</tspan> <tspan class="math">&#960;</tspan><tspan baseline-shift="sub" font-size="9">k</tspan> &#8214;<tspan class="mathb">q</tspan><tspan baseline-shift="sub" font-size="9">k</tspan>&#8722;<tspan class="mathb">q&#770;</tspan>&#8214;<tspan baseline-shift="super" font-size="9">2</tspan></text>
    <text x="28" y="396" font-size="13" fill="#334155">&#8226; Across-ray <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="9">&#8869;</tspan> &amp; along-ray <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="9">&#8741;</tspan><tspan baseline-shift="super" font-size="9">2</tspan> = exp(<tspan class="math">&#8467;</tspan><tspan baseline-shift="sub" font-size="9">&#8741;</tspan>)&#8730;<tspan class="math">V</tspan></text>
    <text x="28" y="420" font-size="13" fill="#334155">&#8226; Non-rigid residual head <tspan class="mathb">&#916;</tspan>: <tspan class="mathb">f</tspan><tspan baseline-shift="sub" font-size="9">obs</tspan> = (<tspan class="mathb">q&#770;</tspan> &#8722; <tspan class="mathb">p</tspan>) + <tspan class="mathb">&#916;</tspan></text>
    <text x="28" y="446" font-size="12.5" font-weight="600" fill="#0f766e">&#8226; Trained via two-view supervision only (zero depth labels)</text>
  </g>

  <line x1="1758" y1="312" x2="1788" y2="312" stroke="#0d9488" stroke-width="3.0" marker-end="url(#arr-teal)"/>

  <!-- ================= STAGE 6: EGO-MOTION PRIOR OUTPUT CARD (x=1792..2290, w=498) ================= -->
  <g transform="translate(1792,78)" filter="url(#card-sh)">
    <rect x="0" y="0" width="498" height="492" rx="14" fill="url(#prior-bg)" stroke="#34d399" stroke-width="2.0"/>
    <rect x="0" y="0" width="498" height="38" rx="14" fill="url(#hdr-teal)"/>
    <rect x="0" y="24" width="498" height="14" fill="url(#hdr-teal)"/>
    <text x="249" y="25" font-size="18" font-weight="800" fill="#ffffff" text-anchor="middle">6. Compact Ego-Motion Prior (EgoPrior)</text>

    <!-- Pair-Level Geometry Pills + Circular Roll Gauge -->
    <g transform="translate(18,54)">
      <text x="0" y="16" font-size="15" font-weight="700" fill="#064e3b">Pair-Level Projective Geometry:</text>
      <rect x="0"   y="26" width="138" height="38" rx="19" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.5"/>
      <text x="69"  y="50" font-size="15" font-weight="700" fill="#065f46" text-anchor="middle">Roll <tspan class="math">&#952;&#770;</tspan>, conf <tspan class="math">c</tspan><tspan baseline-shift="sub" font-size="10">&#952;</tspan></text>

      <rect x="148" y="26" width="138" height="38" rx="19" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.5"/>
      <text x="217" y="50" font-size="15" font-weight="700" fill="#065f46" text-anchor="middle">Pose (<tspan class="mathb">R</tspan>, <tspan class="mathb">u</tspan>)</text>

      <rect x="0"   y="74" width="138" height="38" rx="19" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.5"/>
      <text x="69"  y="98" font-size="15" font-weight="700" fill="#065f46" text-anchor="middle">Matrices <tspan class="mathb">H</tspan>, <tspan class="mathb">F</tspan></text>

      <rect x="148" y="74" width="138" height="38" rx="19" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.5"/>
      <text x="217" y="98" font-size="15" font-weight="700" fill="#065f46" text-anchor="middle">Gate <tspan class="math">g</tspan> &#8712; [0, 1]</text>

      <!-- Precision Roll Gauge -->
      <g transform="translate(382,78)">
        <circle cx="0" cy="0" r="68" fill="#ffffff" stroke="#34d399" stroke-width="2.4"/>
        <g stroke="#cbd5e1" stroke-width="1.8">
          <line x1="0" y1="-68" x2="0" y2="-56"/><line x1="68" y1="0" x2="56" y2="0"/>
          <line x1="0" y1="68" x2="0" y2="56"/><line x1="-68" y1="0" x2="-56" y2="0"/>
        </g>
        <line x1="0" y1="0" x2="0" y2="-52" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4 3"/>
        <path d="M 0,-42 A 42,42 0 0,1 41.2,-8.1" fill="none" stroke="#10b981" stroke-width="5.5" opacity="0.55"/>
        <line x1="0" y1="0" x2="52" y2="-10" stroke="#1d4ed8" stroke-width="4.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="5.5" fill="#1d4ed8"/>
        <text x="0" y="34" font-size="16" font-weight="800" fill="#0f172a" text-anchor="middle">&#952;&#770; = 79.1&#176;</text>
        <text x="0" y="51" font-size="12.5" font-weight="600" fill="#047857" text-anchor="middle">c<tspan baseline-shift="sub" font-size="8.5">&#952;</tspan>=0.98, g=0.81</text>
      </g>
    </g>

    <!-- Per-Cell Search-Space Summary -->
    <rect x="18" y="218" width="462" height="164" rx="11" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.5"/>
    <text x="34" y="244" font-size="15.5" font-weight="700" fill="#064e3b">Per-Cell Search-Space Distribution (Native Coordinates):</text>
    <text x="34" y="271" font-size="14" fill="#1e293b">&#8226; Rigid ego-motion target <tspan class="mathb">q&#770;</tspan><tspan baseline-shift="sub" font-size="9.5">i</tspan> = <tspan class="mathb">p</tspan><tspan baseline-shift="sub" font-size="9.5">A,i</tspan> + <tspan class="mathb">f</tspan><tspan baseline-shift="sub" font-size="9.5">ego</tspan>(<tspan class="mathb">p</tspan><tspan baseline-shift="sub" font-size="9.5">A,i</tspan>)</text>
    <text x="34" y="297" font-size="14" fill="#1e293b">&#8226; Anisotropic uncertainties (<tspan class="math" font-weight="700" fill="#1d4ed8">&#963;</tspan><tspan baseline-shift="sub" font-size="9.5" fill="#1d4ed8">&#8869;</tspan> across epipolar line, <tspan class="math" font-weight="700" fill="#047857">&#963;</tspan><tspan baseline-shift="sub" font-size="9.5" fill="#047857">&#8741;</tspan> along ray)</text>
    <text x="34" y="323" font-size="14" fill="#1e293b">&#8226; Static-scene probability <tspan class="math">s&#770;</tspan>(<tspan class="mathb">p</tspan><tspan baseline-shift="sub" font-size="9.5">A,i</tspan>) &#8712; (0, 1) &amp; visibility mask</text>
    <text x="34" y="351" font-size="13.5" font-weight="600" fill="#0f766e">&#8226; Zero-parameter log-polar <tspan font-weight="700">RotaryAnchor</tspan> (<tspan class="math">&#952;&#770;</tspan><tspan baseline-shift="sub" font-size="9">anc</tspan>, PSR) for pure roll</text>

    <!-- Key Property Callout -->
    <rect x="18" y="394" width="462" height="80" rx="10" fill="#064e3b"/>
    <text x="249" y="422" font-size="15" font-weight="700" fill="#a7f3d0" text-anchor="middle">Why Matching-Native Decoupling Beats Foundation Warps:</text>
    <text x="249" y="445" font-size="13.5" fill="#ecfdf5" text-anchor="middle">21&#215; faster than VGGT &#183; holds 61&#8211;71% at 180&#176; (vs. VGGT 11&#8211;16%)</text>
    <text x="249" y="464" font-size="13" fill="#6ee7b7" text-anchor="middle">preserves non-rigid tissue motion (88.9% vs. SIFT 7.2% on rolled tissue)</text>
  </g>

  <!-- ======================================================================================== -->
  <!-- TIER B BANNER: Plug-and-Play Conditioning of Strictly Frozen Extractors & Matchers       -->
  <!-- ======================================================================================== -->
  <rect x="30" y="612" width="38" height="34" rx="8" fill="#0f766e"/>
  <text x="49" y="636" font-size="23" font-weight="800" fill="#ffffff" text-anchor="middle">b</text>
  <text x="80" y="635" font-size="21" font-weight="700" fill="#0f172a">Zero-Retraining Search-Space Conditioning</text>
  <text x="536" y="635" font-size="17" fill="#475569">&#8212; plug-and-play interfaces for sparse keypoint, detector-free semi-dense, and dense warp matchers</text>
  <line x1="30" y1="656" x2="2290" y2="656" stroke="#cbd5e1" stroke-width="1.6"/>

  <!-- Routing buses from Ego-Motion Prior into Tier B -->
  <path d="M 1920 570 C 1680 650, 680 622, 390 670" fill="none" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="7 4" marker-end="url(#arr-teal)"/>
  <path d="M 2040 570 C 1880 644, 1340 626, 1140 670" fill="none" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="7 4" marker-end="url(#arr-teal)"/>
  <path d="M 2160 570 C 2160 628, 1960 632, 1890 670" fill="none" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="7 4" marker-end="url(#arr-teal)"/>

  <!-- ================= B1: CANONICAL ORIENTATION & ARBITRATION (x=30..744, w=714) ================= -->
  <g transform="translate(30,674)" filter="url(#card-sh)">
    <rect x="0" y="0" width="714" height="576" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="714" height="38" rx="14" fill="url(#hdr-teal)"/>
    <rect x="0" y="24" width="714" height="14" fill="url(#hdr-teal)"/>
    <text x="357" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">Interface I: Principal-Point Canonical De-Roll &amp; Inlier Arbitration</text>

    <!-- Visual Pair: I_A and De-rolled I_B -->
    <image href="{uri('imgA.png')}" x="24" y="54" width="210" height="196" preserveAspectRatio="xMidYMid slice"/>
    <rect x="24" y="54" width="210" height="196" fill="none" stroke="#64748b" stroke-width="1.5"/>
    <rect x="32" y="62" width="44" height="24" rx="4" fill="#0f172a" opacity="0.8"/>
    <text x="54" y="79" font-size="15" font-weight="700" fill="#ffffff" text-anchor="middle"><tspan class="math">I</tspan><tspan baseline-shift="sub" font-size="10">A</tspan></text>

    <image href="{uri('imgB_derolled.png')}" x="252" y="54" width="210" height="196" preserveAspectRatio="xMidYMid slice"/>
    <rect x="252" y="54" width="210" height="196" fill="none" stroke="#059669" stroke-width="2.2"/>
    <rect x="260" y="62" width="148" height="24" rx="4" fill="#065f46" opacity="0.9"/>
    <text x="334" y="79" font-size="14.5" font-weight="700" fill="#ffffff" text-anchor="middle">Canonical <tspan class="math">I&#771;</tspan><tspan baseline-shift="sub" font-size="10">B</tspan> (&#8722;<tspan class="math">&#952;&#770;</tspan>)</text>

    <!-- Right of images: Exact Similarity Transform Flow -->
    <rect x="478" y="54" width="216" height="196" rx="10" fill="#ffffff" stroke="#99f6e4" stroke-width="1.5"/>
    <text x="586" y="80" font-size="14.5" font-weight="700" fill="#064e3b" text-anchor="middle">Exact Similarity Transform</text>
    <rect x="490" y="92" width="192" height="42" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
    <text x="586" y="118" font-size="14" font-weight="700" fill="#0f172a" text-anchor="middle"><tspan class="mathb">A</tspan>(&#8722;<tspan class="math">&#952;&#770;</tspan>) = <tspan class="mathb">K</tspan><tspan baseline-shift="sub" font-size="9.5">B</tspan><tspan class="mathb">R</tspan><tspan baseline-shift="sub" font-size="9.5">z</tspan>(&#8722;<tspan class="math">&#952;&#770;</tspan>)<tspan class="mathb">K</tspan><tspan baseline-shift="sub" font-size="9.5">B</tspan><tspan baseline-shift="super" font-size="9.5">&#8722;1</tspan></text>
    <text x="494" y="156" font-size="12.5" fill="#334155">&#8226; Zero depth extrapolation</text>
    <text x="494" y="177" font-size="12.5" fill="#334155">&#8226; Zero interior holes</text>
    <text x="494" y="198" font-size="12.5" fill="#334155">&#8226; 3&#215;3 border mask erosion</text>
    <text x="494" y="219" font-size="12.5" font-weight="600" fill="#047857">&#8226; Exact unmap <tspan class="mathb">p</tspan><tspan baseline-shift="sub" font-size="9">B</tspan> = <tspan class="mathb">A</tspan>(+<tspan class="math">&#952;&#770;</tspan>)<tspan class="mathb">p&#771;</tspan><tspan baseline-shift="sub" font-size="9">B</tspan></text>

    <!-- Bottom Schematic: Selective Gate & Two-Hypothesis Inlier Arbitration (deroll_sel) -->
    <rect x="20" y="266" width="674" height="292" rx="11" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
    <text x="38" y="294" font-size="16" font-weight="700" fill="#0f172a">Selective Roll Gating &amp; Two-Hypothesis RANSAC-Inlier Arbitration (deroll_sel):</text>

    <!-- Flow schematic inside B1 bottom -->
    <g transform="translate(36,312)">
      <!-- Hypothesis 1 -->
      <rect x="0" y="8" width="188" height="62" rx="8" fill="#ecfdf5" stroke="#34d399" stroke-width="1.5"/>
      <text x="94" y="33" font-size="14" font-weight="700" fill="#065f46" text-anchor="middle">Hypothesis 1: <tspan class="math">&#952;&#770;</tspan><tspan baseline-shift="sub" font-size="9.5">EpiHDec</tspan></text>
      <text x="94" y="54" font-size="12" fill="#047857" text-anchor="middle">strong on wide 3-D &amp; mucosa</text>

      <!-- Hypothesis 2 -->
      <rect x="0" y="88" width="188" height="62" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
      <text x="94" y="113" font-size="14" font-weight="700" fill="#1e40af" text-anchor="middle">Hypothesis 2: <tspan class="math">&#952;&#770;</tspan><tspan baseline-shift="sub" font-size="9.5">aux</tspan></text>
      <text x="94" y="134" font-size="12" fill="#1d4ed8" text-anchor="middle">SIFT RANSAC or RotaryAnchor</text>

      <line x1="192" y1="39" x2="236" y2="68" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>
      <line x1="192" y1="119" x2="236" y2="90" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

      <!-- Arbitrator Node -->
      <rect x="242" y="34" width="214" height="92" rx="10" fill="#f8fafc" stroke="#475569" stroke-width="1.6"/>
      <use href="#snowflake" x="434" y="52" transform="scale(0.85)"/>
      <text x="342" y="60" font-size="14" font-weight="700" fill="#0f172a" text-anchor="middle">Frozen Matcher (&#215;2 if |&#916;&#952;|&gt;5&#176;)</text>
      <text x="349" y="82" font-size="12.5" fill="#334155" text-anchor="middle">+ PoseLib / MAGSAC++ Fit</text>
      <text x="349" y="104" font-size="12.5" font-weight="700" fill="#0f766e" text-anchor="middle">arg max (# geometric inliers)</text>

      <line x1="460" y1="80" x2="494" y2="80" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arr-teal)"/>

      <!-- Result Box -->
      <rect x="500" y="34" width="142" height="92" rx="10" fill="#ecfdf5" stroke="#10b981" stroke-width="1.6"/>
      <text x="571" y="62" font-size="13.5" font-weight="700" fill="#064e3b" text-anchor="middle">6&#215; Cheaper</text>
      <text x="571" y="82" font-size="12.5" fill="#065f46" text-anchor="middle">than 12-Rot</text>
      <text x="571" y="102" font-size="12" font-weight="600" fill="#047857" text-anchor="middle">100% HPatches</text>
    </g>

    <text x="38" y="498" font-size="13.5" fill="#334155">&#8226; <tspan font-weight="700" fill="#0f172a">Optional Selective Gate (|<tspan class="math">&#952;&#770;</tspan>| &#8805; 10&#176;):</tspan> skips resampling on upright pairs (eliminates 0&#176; interpolation loss on</text>
    <text x="52" y="520" font-size="13.5" fill="#334155">Endoscopy &amp; HPatches while firing on 98%&#8211;100% of 60&#176;&#8211;180&#176; rolled pairs across MegaDepth, TUM, and Endoscopy).</text>
    <text x="38" y="544" font-size="13.5" fill="#047857" font-weight="600">&#8226; Unifies neural cross-domain recall (wet tissue, wide 3-D) with exact SIFT/polar precision (planar facades, KITTI).</text>
  </g>

  <!-- ================= B2: ANISOTROPIC EPIPOLAR-PARALLAX BIAS (x=766..1498, w=732) ================= -->
  <g transform="translate(766,674)" filter="url(#card-sh)">
    <rect x="0" y="0" width="732" height="576" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="732" height="38" rx="14" fill="url(#hdr-teal)"/>
    <rect x="0" y="24" width="732" height="14" fill="url(#hdr-teal)"/>
    <text x="366" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">Interface II: Gated Anisotropic Epipolar&#8211;Parallax Logit Bias (Zero Resampling)</text>

    <!-- Left: True 2-D Epipolar-Parallax Coordinate Frame Geometric Diagram! -->
    <rect x="20" y="54" width="332" height="248" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5"/>
    <text x="186" y="76" font-size="14" font-weight="700" fill="#1e3a8a" text-anchor="middle">Epipolar Tangent&#8211;Normal Frame on <tspan class="math">I</tspan><tspan baseline-shift="sub" font-size="9.5">B</tspan></text>
    <g transform="translate(34,90)">
      <!-- Subtle image grid background -->
      <rect x="0" y="0" width="304" height="196" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>
      <!-- Epipolar line l_i = F p_i -->
      <line x1="12" y1="158" x2="292" y2="46" stroke="#2563eb" stroke-width="2.2"/>
      <text x="242" y="42" font-size="13" font-weight="700" fill="#1d4ed8"><tspan class="mathb">l</tspan><tspan baseline-shift="sub" font-size="9">i</tspan> = <tspan class="mathb">F</tspan><tspan class="mathb">p&#771;</tspan><tspan baseline-shift="sub" font-size="9">i</tspan><tspan baseline-shift="super" font-size="9">A</tspan></text>

      <!-- Rotated Anisotropic Mahalanobis Ellipses along l_i (angle = -21.8 deg) -->
      <g transform="translate(148,104) rotate(-21.8)">
        <ellipse cx="0" cy="0" rx="92" ry="28" fill="#99f6e4" fill-opacity="0.35" stroke="#0d9488" stroke-width="1.4" stroke-dasharray="4 3"/>
        <ellipse cx="0" cy="0" rx="56" ry="15" fill="#5eead4" fill-opacity="0.45" stroke="#059669" stroke-width="1.8"/>
        <!-- Along-ray axis sigma_parallel -->
        <line x1="-88" y1="0" x2="88" y2="0" stroke="#047857" stroke-width="1.6"/>
        <text x="52" y="13" font-size="12.5" font-weight="700" fill="#064e3b">2&#963;<tspan baseline-shift="sub" font-size="8.5">&#8741;</tspan> (wide)</text>
        <!-- Across-ray normal axis sigma_perp -->
        <line x1="0" y1="-38" x2="0" y2="38" stroke="#dc2626" stroke-width="1.8"/>
        <text x="6" y="-22" font-size="12.5" font-weight="700" fill="#b91c1c">2&#963;<tspan baseline-shift="sub" font-size="8.5">&#8869;</tspan> (sharp)</text>
        <circle cx="0" cy="0" r="4.5" fill="#065f46"/>
      </g>
      <text x="148" y="128" font-size="13" font-weight="700" fill="#064e3b"><tspan class="mathb">q&#770;</tspan><tspan baseline-shift="sub" font-size="9">i</tspan></text>

      <!-- Candidate point p_j^B -->
      <circle cx="204" cy="48" r="4.5" fill="#dc2626"/>
      <text x="214" y="52" font-size="13" font-weight="700" fill="#991b1b"><tspan class="mathb">p</tspan><tspan baseline-shift="sub" font-size="9">j</tspan><tspan baseline-shift="super" font-size="9">B</tspan></text>
      <line x1="204" y1="48" x2="216" y2="77" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="3 2"/>
      <text x="182" y="68" font-size="12" font-weight="700" fill="#b91c1c"><tspan class="math">d</tspan><tspan baseline-shift="sub" font-size="8.5">&#8869;</tspan></text>

      <text x="152" y="186" font-size="12" fill="#475569" text-anchor="middle">never penalizes unknown depth along <tspan class="mathb">l</tspan><tspan baseline-shift="sub" font-size="8.5">i</tspan> (<tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="8.5">&#8741;</tspan> &#8811; <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="8.5">&#8869;</tspan>)</text>
    </g>

    <!-- Right: Real Overlay + Additive Cross-Attention Injection -->
    <image href="{uri('imgB.png')}" x="366" y="54" width="164" height="156" preserveAspectRatio="xMidYMid slice"/>
    <image href="{uri('overlay.png')}" x="366" y="54" width="164" height="156" preserveAspectRatio="xMidYMid slice"/>
    <rect x="366" y="54" width="164" height="156" fill="none" stroke="#2563eb" stroke-width="1.5"/>

    <rect x="540" y="54" width="172" height="156" rx="9" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4"/>
    <use href="#snowflake" x="692" y="72" transform="scale(0.85)"/>
    <text x="620" y="78" font-size="13.5" font-weight="700" fill="#1e3a8a" text-anchor="middle">Drop-In Adapters</text>
    <text x="552" y="104" font-size="12.5" font-weight="600" fill="#1e40af">&#8226; LightGlue:</text>
    <text x="562" y="122" font-size="12" fill="#334155">all CrossBlock logits</text>
    <text x="552" y="148" font-size="12.5" font-weight="600" fill="#1e40af">&#8226; EfficientLoFTR:</text>
    <text x="562" y="166" font-size="12" fill="#334155">1/8 CoarseMatching</text>
    <text x="626" y="194" font-size="12.5" font-weight="700" fill="#047857" text-anchor="middle">S&#8242;<tspan baseline-shift="sub" font-size="8.5">ij</tspan> = S<tspan baseline-shift="sub" font-size="8.5">ij</tspan> + b<tspan baseline-shift="sub" font-size="8.5">ij</tspan></text>

    <text x="539" y="234" font-size="12.5" fill="#475569" text-anchor="middle">0&#176; pixels stay 100% untouched;</text>
    <text x="539" y="254" font-size="12.5" font-weight="600" fill="#0f766e" text-anchor="middle">3.6-px probe: 27.5 &#8594; 42.9 AUC@5</text>
    <text x="539" y="274" font-size="12" fill="#1d4ed8" text-anchor="middle">(31/45 wins, sign-test p = 0.016)</text>

    <!-- Bottom Equations Card: Anisotropic Logit Bias + Dynamic Rigidity Weight -->
    <rect x="20" y="314" width="692" height="244" rx="11" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
    <text x="38" y="342" font-size="15.5" font-weight="700" fill="#0f172a">Closed-Form Anisotropic Log-Gaussian Bias &amp; Static-Rigidity Separation:</text>

    <rect x="36" y="356" width="660" height="52" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3"/>
    <text x="366" y="388" font-size="16" font-weight="700" fill="#0f172a" text-anchor="middle"><tspan class="math">b</tspan><tspan baseline-shift="sub" font-size="10.5">ij</tspan> = &#8722; clip&#8201;( &#189; <tspan class="math">g</tspan> &#183; [ <tspan class="math">d</tspan><tspan baseline-shift="sub" font-size="10.5">&#8869;</tspan><tspan baseline-shift="super" font-size="10">2</tspan> / <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="10.5">&#8869;</tspan><tspan baseline-shift="super" font-size="10">2</tspan>  +  <tspan class="math">d</tspan><tspan baseline-shift="sub" font-size="10.5">&#8741;</tspan><tspan baseline-shift="super" font-size="10">2</tspan> / max(<tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="10.5">&#8869;</tspan>, <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="10.5">&#8741;</tspan>)<tspan baseline-shift="super" font-size="10">2</tspan> ],  0,  16 )</text>

    <rect x="36" y="420" width="660" height="48" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.3"/>
    <text x="366" y="450" font-size="15.5" font-weight="700" fill="#064e3b" text-anchor="middle">Rigidity Weight   <tspan class="math">w</tspan><tspan baseline-shift="sub" font-size="10.5">i</tspan> = <tspan class="math">s&#770;</tspan>(<tspan class="mathb">p</tspan><tspan baseline-shift="sub" font-size="10">i</tspan><tspan baseline-shift="super" font-size="10">A</tspan>) &#183; exp&#8201;( &#8722;&#189; <tspan class="math">d</tspan><tspan baseline-shift="sub" font-size="10.5">&#8869;</tspan><tspan baseline-shift="super" font-size="10">2</tspan> / <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="10.5">&#8869;</tspan><tspan baseline-shift="super" font-size="10">2</tspan> )   &#8594;   down-weights moving people / deforming tissue in RANSAC</text>

    <text x="38" y="494" font-size="13.5" fill="#334155">&#8226; <tspan font-weight="700">Graceful Degeneration:</tspan> when <tspan class="math">&#963;</tspan><tspan baseline-shift="sub" font-size="9">&#8741;</tspan> is large, <tspan class="math">b</tspan><tspan baseline-shift="sub" font-size="9">ij</tspan> becomes an exact epipolar band; when <tspan class="math">g</tspan>=0, recovers exact baseline.</text>
    <text x="38" y="518" font-size="13.5" fill="#334155">&#8226; <tspan font-weight="700">Bounded Override:</tspan> capped at 16 logits so distinctive local appearance always overrules imperfect geometry.</text>
    <text x="38" y="542" font-size="13.5" font-weight="600" fill="#047857">&#8226; Improves coupled non-rigid endoscopy (SP+LG +98% rel., ELoFTR +2.9 AUC@5) &amp; natural laparoscopic twist.</text>
  </g>

  <!-- ================= B3: RESTORED FROZEN MATCHERS ECOSYSTEM (x=1520..2290, w=770) ================= -->
  <g transform="translate(1520,674)" filter="url(#card-sh)">
    <rect x="0" y="0" width="770" height="576" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="770" height="38" rx="14" fill="url(#hdr-navy)"/>
    <rect x="0" y="24" width="770" height="14" fill="url(#hdr-navy)"/>
    <text x="385" y="25" font-size="17.5" font-weight="700" fill="#ffffff" text-anchor="middle">Restored Correspondence Across Any Frozen Matcher (Zero Weight Updates)</text>

    <!-- Qualitative Restored Result -->
    <image href="{uri('matches.png')}" x="22" y="54" width="406" height="398" preserveAspectRatio="xMidYMid slice"/>
    <rect x="22" y="54" width="406" height="398" fill="none" stroke="#059669" stroke-width="2.2"/>
    <rect x="22" y="464" width="406" height="92" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>
    <text x="225" y="490" font-size="15" font-weight="800" fill="#064e3b" text-anchor="middle">Frozen EfficientLoFTR + EpiHDec (90&#176; Roll):</text>
    <text x="225" y="514" font-size="14" font-weight="700" fill="#047857" text-anchor="middle">520 Inlier Matches &#183; 1.4&#176; Pose Error (vs. 85.8&#176; Plain)</text>
    <text x="225" y="538" font-size="12.5" fill="#065f46" text-anchor="middle">12,159 Chained Video Links &#183; Zero Lost Trajectory Links</text>

    <!-- Right Column: Structured 4 Matcher Families (9 Matchers) -->
    <g transform="translate(446,54)">
      <text x="152" y="18" font-size="15.5" font-weight="700" fill="#0f172a" text-anchor="middle">Plug-and-Play Across 4 Families:</text>

      <!-- Family 1 -->
      <rect x="0" y="30" width="304" height="94" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.4"/>
      <use href="#snowflake" x="282" y="50" transform="scale(0.9)"/>
      <text x="14" y="53" font-size="13.5" font-weight="700" fill="#1e3a8a">Sparse Keypoint + Attentional GNN</text>
      <text x="14" y="75" font-size="13" fill="#334155">&#8226; SuperPoint + LightGlue (3.7 &#8594; <tspan font-weight="700" fill="#059669">59.6%</tspan>)</text>
      <text x="14" y="95" font-size="13" fill="#334155">&#8226; DISK + LG &amp; ALIKED + LG (4.9 &#8594; <tspan font-weight="700" fill="#059669">60.7%</tspan>)</text>
      <text x="14" y="114" font-size="12" fill="#64748b">YFCC100M 60&#176;: 0.7% &#8594; 62.3% (Oracle 62.5%)</text>

      <!-- Family 2 -->
      <rect x="0" y="136" width="304" height="82" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.4"/>
      <use href="#snowflake" x="282" y="156" transform="scale(0.9)"/>
      <text x="14" y="159" font-size="13.5" font-weight="700" fill="#1e3a8a">Accelerated &amp; Handcrafted Sparse</text>
      <text x="14" y="181" font-size="13" fill="#334155">&#8226; XFeat &amp; XFeat* (0.0 &#8594; <tspan font-weight="700" fill="#059669">45.5%</tspan> MD)</text>
      <text x="14" y="202" font-size="13" fill="#334155">&#8226; SIFT + MNN (22.8 &#8594; <tspan font-weight="700" fill="#059669">41.2%</tspan> MD)</text>

      <!-- Family 3 -->
      <rect x="0" y="230" width="304" height="94" rx="10" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.6"/>
      <use href="#snowflake" x="282" y="250" transform="scale(0.9)"/>
      <text x="14" y="253" font-size="13.5" font-weight="700" fill="#064e3b">Detector-Free Semi-Dense Transformer</text>
      <text x="14" y="275" font-size="13" fill="#334155">&#8226; EfficientLoFTR (2.7 &#8594; <tspan font-weight="700" fill="#059669">66.2%</tspan> MD)</text>
      <text x="14" y="295" font-size="13" fill="#334155">&#8226; YFCC100M 60&#176;: 0.0 &#8594; <tspan font-weight="700" fill="#059669">73.9%</tspan> (<tspan class="math">n</tspan>=945)</text>
      <text x="14" y="314" font-size="12" font-weight="600" fill="#047857">&#8226; Endoscopy 60&#176;: 1.6 &#8594; 52.8% (p = 1.6e&#8722;41)</text>

      <!-- Family 4 -->
      <rect x="0" y="336" width="304" height="94" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.4"/>
      <use href="#snowflake" x="282" y="356" transform="scale(0.9)"/>
      <text x="14" y="359" font-size="13.5" font-weight="700" fill="#1e3a8a">Dense Foundation Warp &amp; Flow</text>
      <text x="14" y="381" font-size="13" fill="#334155">&#8226; RoMa (0.0 &#8594; <tspan font-weight="700" fill="#059669">70.9%</tspan> at 180&#176; MD)</text>
      <text x="14" y="401" font-size="13" fill="#334155">&#8226; UFM-Base (17.0 &#8594; <tspan font-weight="700" fill="#059669">36.7%</tspan> MD)</text>
      <text x="14" y="420" font-size="12" fill="#64748b">StereoMIS da Vinci 60&#176;: 4.34 &#8594; 5.03% (Oracle 5.19%)</text>

      <!-- Bottom note -->
      <rect x="0" y="442" width="304" height="60" rx="9" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.3"/>
      <text x="152" y="466" font-size="13" font-weight="700" fill="#1e3a8a" text-anchor="middle">One Single Frozen EpiHDec Checkpoint</text>
      <text x="152" y="487" font-size="12" fill="#475569" text-anchor="middle">serves all 9 matchers &amp; 10 benchmarks out-of-the-box</text>
    </g>
  </g>
</svg>
</body>
</html>
"""

html_path = FIG_DIR / "framework_v3_tpami.html"
raw_pdf = FIG_DIR / "framework_v3_raw.pdf"
final_pdf = FIG_DIR / "fig_framework.pdf"
final_png = FIG_DIR / "fig_framework.png"

html_path.write_text(HTML, encoding="utf-8")

edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([
    edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
    f"--print-to-pdf={raw_pdf}", html_path.resolve().as_uri()
], check=True)

doc = fitz.open(raw_pdf)
page = doc[0]
rect = page.rect
target_h = rect.width * (H_PX / W_PX)
page.set_cropbox(fitz.Rect(0, 0, rect.width, min(rect.height, target_h)))
doc.save(final_pdf, deflate=True)
doc[0].get_pixmap(dpi=220, alpha=False).save(final_png)
doc.close()
if raw_pdf.exists():
    raw_pdf.unlink()
print("Saved TPAMI-grade vector fig_framework.pdf & fig_framework.png!")
