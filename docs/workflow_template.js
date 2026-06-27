const pptxgen = require("pptxgenjs");

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "run_process.sh Workflow";

// Color palette: Forest & Ecology theme
const C = {
  darkGreen:  "1A3C2A",
  midGreen:   "2C5F2D",
  lightGreen: "97BC62",
  cream:      "F5F5F0",
  white:      "FFFFFF",
  charcoal:   "2D2D2D",
  muted:      "6B7280",
  accent:     "4CAF50",
  deforest:   "B85042",
  card:       "F0F4EC",
};

// ─── SLIDE 1: TITLE ───────────────────────────────────────────────
{
  const slide = pres.addSlide();
  slide.background = { color: C.darkGreen };

  // Decorative top bar
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.12, fill: { color: C.lightGreen }, line: { color: C.lightGreen }
  });
  // Decorative left sidebar
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.12, h: 5.625, fill: { color: C.lightGreen }, line: { color: C.lightGreen }
  });

  // Subtitle tag
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 1.4, w: 2.8, h: 0.38, fill: { color: C.lightGreen }, line: { color: C.lightGreen }
  });
  slide.addText("BASH SCRIPT ANALYSIS", {
    x: 0.6, y: 1.4, w: 2.8, h: 0.38,
    fontSize: 9, bold: true, color: C.darkGreen,
    align: "center", valign: "middle", margin: 0
  });

  // Main title
  slide.addText("run_process.sh", {
    x: 0.6, y: 1.95, w: 8.5, h: 1.1,
    fontSize: 52, bold: true, color: C.white,
    fontFace: "Cambria", align: "left", valign: "middle"
  });

  // Subtitle
  slide.addText("Forest Fragmentation Analysis Workflow", {
    x: 0.6, y: 3.0, w: 8, h: 0.55,
    fontSize: 22, color: C.lightGreen, fontFace: "Calibri Light",
    align: "left", italic: true
  });

  // Description
  slide.addText("A step-by-step breakdown of the QGIS/GRASS processing pipeline\nfor simulating and quantifying landscape fragmentation", {
    x: 0.6, y: 3.65, w: 8, h: 0.75,
    fontSize: 13, color: "C8D8C0", fontFace: "Calibri", align: "left"
  });

  // Bottom label
  slide.addText("6 Processing Steps  ·  QGIS & GRASS GIS  ·  Spatial Ecology", {
    x: 0.6, y: 5.15, w: 9, h: 0.3,
    fontSize: 10, color: "7A9C7A", fontFace: "Calibri", align: "left"
  });
}

// ─── SLIDE 2: OVERVIEW / PIPELINE ─────────────────────────────────
{
  const slide = pres.addSlide();
  slide.background = { color: C.cream };

  // Header bar
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.75, fill: { color: C.midGreen }, line: { color: C.midGreen }
  });
  slide.addText("PIPELINE OVERVIEW", {
    x: 0.4, y: 0, w: 9, h: 0.75,
    fontSize: 20, bold: true, color: C.white, fontFace: "Cambria",
    align: "left", valign: "middle"
  });

  // Intro text
  slide.addText("run_process.sh executes 6 sequential QGIS/GRASS operations to simulate random deforestation and measure the resulting forest patch structure.", {
    x: 0.4, y: 0.85, w: 9.2, h: 0.55,
    fontSize: 12.5, color: C.charcoal, fontFace: "Calibri"
  });

  // Step boxes
  const steps = [
    { num: "1", label: "Binary\nRaster",    color: C.midGreen,  desc: "Threshold random\nraster → 0/1 map" },
    { num: "2", label: "QC\nCheck",         color: "5C8A5C",    desc: "Verify deforestation\npercentage" },
    { num: "3", label: "Null\nMask",        color: "7AB27A",    desc: "Set deforested\npixels to NoData" },
    { num: "4", label: "Clump\nPatches",    color: C.lightGreen, desc: "Label contiguous\nforest patches" },
    { num: "5", label: "Zonal\nStats",      color: "B8C87A",    desc: "Area (m²) per\npatch" },
    { num: "6", label: "Summary\nStats",    color: C.deforest,  desc: "Stats across\npatch sizes → CSV" },
  ];

  const bw = 1.35, bh = 2.2, startX = 0.35, y = 1.55, gap = 0.1;
  steps.forEach((s, i) => {
    const x = startX + i * (bw + gap);
    // Card background
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y, w: bw, h: bh,
      fill: { color: C.white },
      line: { color: "D0D8C8", width: 1 },
      shadow: { type: "outer", blur: 4, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
    });
    // Colored top accent
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y, w: bw, h: 0.5, fill: { color: s.color }, line: { color: s.color }
    });
    // Step number
    slide.addText(s.num, {
      x, y, w: bw, h: 0.5,
      fontSize: 18, bold: true, color: C.white,
      align: "center", valign: "middle", margin: 0
    });
    // Label
    slide.addText(s.label, {
      x, y: y + 0.55, w: bw, h: 0.75,
      fontSize: 12, bold: true, color: C.charcoal, fontFace: "Cambria",
      align: "center", valign: "middle"
    });
    // Description
    slide.addText(s.desc, {
      x, y: y + 1.3, w: bw, h: 0.75,
      fontSize: 10, color: C.muted, fontFace: "Calibri",
      align: "center", valign: "top"
    });
    // Arrow (except after last)
    if (i < steps.length - 1) {
      slide.addShape(pres.shapes.LINE, {
        x: x + bw, y: y + bh / 2, w: gap, h: 0,
        line: { color: C.midGreen, width: 1.5 }
      });
    }
  });

  // Input/Output labels
  slide.addText("INPUT: Random uniform raster + deforestation %", {
    x: 0.4, y: 4.05, w: 5, h: 0.3,
    fontSize: 10, color: C.midGreen, bold: true, fontFace: "Calibri"
  });
  slide.addText("OUTPUT: CSV of forest patch size statistics", {
    x: 5.5, y: 4.05, w: 4.2, h: 0.3,
    fontSize: 10, color: C.deforest, bold: true, fontFace: "Calibri", align: "right"
  });
}

// ─── SLIDE 3: STEPS 1 & 2 ─────────────────────────────────────────
{
  const slide = pres.addSlide();
  slide.background = { color: C.cream };

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.75, fill: { color: C.midGreen }, line: { color: C.midGreen }
  });
  slide.addText("STEPS 1 & 2 — Creating & Verifying the Binary Raster", {
    x: 0.4, y: 0, w: 9.2, h: 0.75,
    fontSize: 18, bold: true, color: C.white, fontFace: "Cambria",
    align: "left", valign: "middle"
  });

  // Left card — Step 1
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.35, y: 0.9, w: 4.4, h: 4.4,
    fill: { color: C.white }, line: { color: "D0D8C8", width: 1 },
    shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.35, y: 0.9, w: 4.4, h: 0.08, fill: { color: C.midGreen }, line: { color: C.midGreen }
  });
  slide.addText("STEP 1", {
    x: 0.35, y: 0.95, w: 0.65, h: 0.55,
    fontSize: 11, bold: true, color: C.midGreen, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Binary Raster Creation", {
    x: 1.05, y: 0.95, w: 3.6, h: 0.55,
    fontSize: 16, bold: true, color: C.charcoal, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Tool", {
    x: 0.5, y: 1.6, w: 1.0, h: 0.28,
    fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("native:rastercalc", {
    x: 0.5, y: 1.85, w: 3.8, h: 0.35,
    fontSize: 12, bold: true, color: C.midGreen, fontFace: "Consolas"
  });
  slide.addText("Logic", {
    x: 0.5, y: 2.3, w: 1.0, h: 0.28,
    fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.5, y: 2.6, w: 4.0, h: 0.5, fill: { color: "EBF0E8" }, line: { color: "C8D4C0", width: 1 }
  });
  slide.addText('pixel ≤ PERCENT_DEFOREST  →  1\npixel > PERCENT_DEFOREST  →  0', {
    x: 0.5, y: 2.6, w: 4.0, h: 0.5,
    fontSize: 10, color: C.charcoal, fontFace: "Consolas",
    align: "center", valign: "middle"
  });
  slide.addText("Because the input raster is uniformly distributed [0,1], applying this threshold naturally deforests roughly PERCENT_DEFOREST × 100% of pixels at random spatial locations.", {
    x: 0.5, y: 3.25, w: 4.0, h: 1.1,
    fontSize: 11, color: C.charcoal, fontFace: "Calibri"
  });
  // Labels
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.5, y: 4.5, w: 1.0, h: 0.26, fill: { color: C.midGreen }, line: { color: C.midGreen }
  });
  slide.addText("0 = Forest", {
    x: 0.5, y: 4.5, w: 1.0, h: 0.26, fontSize: 9, bold: true, color: C.white,
    align: "center", valign: "middle", margin: 0
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 1.65, y: 4.5, w: 1.2, h: 0.26, fill: { color: C.deforest }, line: { color: C.deforest }
  });
  slide.addText("1 = Deforested", {
    x: 1.65, y: 4.5, w: 1.2, h: 0.26, fontSize: 9, bold: true, color: C.white,
    align: "center", valign: "middle", margin: 0
  });

  // Right card — Step 2
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.2, y: 0.9, w: 4.4, h: 4.4,
    fill: { color: C.white }, line: { color: "D0D8C8", width: 1 },
    shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.2, y: 0.9, w: 4.4, h: 0.08, fill: { color: "5C8A5C" }, line: { color: "5C8A5C" }
  });
  slide.addText("STEP 2", {
    x: 5.2, y: 0.95, w: 0.65, h: 0.55,
    fontSize: 11, bold: true, color: "5C8A5C", fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Pixel Frequency QC Check", {
    x: 5.9, y: 0.95, w: 3.6, h: 0.55,
    fontSize: 16, bold: true, color: C.charcoal, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Tool", {
    x: 5.35, y: 1.6, w: 1.0, h: 0.28,
    fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("estimate_pixels_fractions.py", {
    x: 5.35, y: 1.85, w: 4.1, h: 0.35,
    fontSize: 11, bold: true, color: "5C8A5C", fontFace: "Consolas"
  });
  slide.addText("Purpose", {
    x: 5.35, y: 2.3, w: 1.5, h: 0.28,
    fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("A borrowed helper from the fragB module, this diagnostic step counts the actual number of 0s and 1s in the binary raster and confirms the pixel ratio matches the intended deforestation percentage.", {
    x: 5.35, y: 2.6, w: 4.1, h: 1.2,
    fontSize: 11, color: C.charcoal, fontFace: "Calibri"
  });
  slide.addText("Note", {
    x: 5.35, y: 3.9, w: 0.7, h: 0.28,
    fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.35, y: 4.2, w: 4.1, h: 0.7,
    fill: { color: "FFF8E8" }, line: { color: "F0D890", width: 1 }
  });
  slide.addText("This is a QC / diagnostic step only. Results are printed to stdout and do not produce a file output.", {
    x: 5.45, y: 4.25, w: 3.9, h: 0.6,
    fontSize: 10, color: "8A7030", fontFace: "Calibri", italic: true
  });
}

// ─── SLIDE 4: STEPS 3 & 4 ─────────────────────────────────────────
{
  const slide = pres.addSlide();
  slide.background = { color: C.cream };

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.75, fill: { color: C.midGreen }, line: { color: C.midGreen }
  });
  slide.addText("STEPS 3 & 4 — Masking & Clumping Forest Patches", {
    x: 0.4, y: 0, w: 9.2, h: 0.75,
    fontSize: 18, bold: true, color: C.white, fontFace: "Cambria",
    align: "left", valign: "middle"
  });

  // Left card — Step 3
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.35, y: 0.9, w: 4.4, h: 4.4,
    fill: { color: C.white }, line: { color: "D0D8C8", width: 1 },
    shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.35, y: 0.9, w: 4.4, h: 0.08, fill: { color: "7AB27A" }, line: { color: "7AB27A" }
  });
  slide.addText("STEP 3", {
    x: 0.35, y: 0.95, w: 0.65, h: 0.55,
    fontSize: 11, bold: true, color: "7AB27A", fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Null Masking (r.null)", {
    x: 1.05, y: 0.95, w: 3.6, h: 0.55,
    fontSize: 16, bold: true, color: C.charcoal, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Tool", {
    x: 0.5, y: 1.6, w: 1.0, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("grass7:r.null", {
    x: 0.5, y: 1.85, w: 3.8, h: 0.35,
    fontSize: 12, bold: true, color: "7AB27A", fontFace: "Consolas"
  });
  slide.addText("Operation", {
    x: 0.5, y: 2.3, w: 1.5, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.5, y: 2.6, w: 4.0, h: 0.4, fill: { color: "EBF0E8" }, line: { color: "C8D4C0", width: 1 }
  });
  slide.addText("setnull=1  (deforested pixels → NoData)", {
    x: 0.5, y: 2.6, w: 4.0, h: 0.4,
    fontSize: 10, color: C.charcoal, fontFace: "Consolas",
    align: "center", valign: "middle"
  });
  slide.addText("Deforested pixels (value = 1) are converted to NoData/null. Only the forested pixels (value = 0) remain as valid data.", {
    x: 0.5, y: 3.15, w: 4.0, h: 0.75,
    fontSize: 11, color: C.charcoal, fontFace: "Calibri"
  });
  slide.addText("Why this matters:", {
    x: 0.5, y: 3.95, w: 3.8, h: 0.28,
    fontSize: 10, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("r.clump (Step 4) can only identify contiguous groups within valid pixels. Nulling deforested areas makes them invisible to the clumping algorithm.", {
    x: 0.5, y: 4.2, w: 4.0, h: 0.9,
    fontSize: 10, color: C.charcoal, fontFace: "Calibri", italic: true
  });

  // Right card — Step 4
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.2, y: 0.9, w: 4.4, h: 4.4,
    fill: { color: C.white }, line: { color: "D0D8C8", width: 1 },
    shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.2, y: 0.9, w: 4.4, h: 0.08, fill: { color: C.lightGreen }, line: { color: C.lightGreen }
  });
  slide.addText("STEP 4", {
    x: 5.2, y: 0.95, w: 0.65, h: 0.55,
    fontSize: 11, bold: true, color: C.lightGreen, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Forest Patch Clumping (r.clump)", {
    x: 5.9, y: 0.95, w: 3.6, h: 0.55,
    fontSize: 15, bold: true, color: C.charcoal, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Tool", {
    x: 5.35, y: 1.6, w: 1.0, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("grass7:r.clump", {
    x: 5.35, y: 1.85, w: 4.1, h: 0.35,
    fontSize: 12, bold: true, color: C.lightGreen, fontFace: "Consolas"
  });
  slide.addText("Operation", {
    x: 5.35, y: 2.3, w: 1.5, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("Each spatially connected group of forest pixels is assigned a unique integer ID. The output raster value for each pixel is its patch ID.", {
    x: 5.35, y: 2.6, w: 4.1, h: 0.9,
    fontSize: 11, color: C.charcoal, fontFace: "Calibri"
  });
  slide.addText("Key parameter:", {
    x: 5.35, y: 3.55, w: 3.8, h: 0.28,
    fontSize: 10, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.35, y: 3.85, w: 4.1, h: 0.55,
    fill: { color: "EBF0E8" }, line: { color: "C8D4C0", width: 1 }
  });
  slide.addText("-d=false  (4-connected, no diagonals)", {
    x: 5.35, y: 3.85, w: 4.1, h: 0.55,
    fontSize: 10, color: C.charcoal, fontFace: "Consolas",
    align: "center", valign: "middle"
  });
  slide.addText("Only N/S/E/W neighbors are considered adjacent. Diagonal pixels are NOT treated as connected.", {
    x: 5.35, y: 4.5, w: 4.1, h: 0.65,
    fontSize: 10, color: C.charcoal, fontFace: "Calibri", italic: true
  });
}

// ─── SLIDE 5: STEPS 5 & 6 ─────────────────────────────────────────
{
  const slide = pres.addSlide();
  slide.background = { color: C.cream };

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.75, fill: { color: C.midGreen }, line: { color: C.midGreen }
  });
  slide.addText("STEPS 5 & 6 — Statistics & Final Output", {
    x: 0.4, y: 0, w: 9.2, h: 0.75,
    fontSize: 18, bold: true, color: C.white, fontFace: "Cambria",
    align: "left", valign: "middle"
  });

  // Left card — Step 5
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.35, y: 0.9, w: 4.4, h: 4.4,
    fill: { color: C.white }, line: { color: "D0D8C8", width: 1 },
    shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.35, y: 0.9, w: 4.4, h: 0.08, fill: { color: "B8C87A" }, line: { color: "B8C87A" }
  });
  slide.addText("STEP 5", {
    x: 0.35, y: 0.95, w: 0.65, h: 0.55,
    fontSize: 11, bold: true, color: "7A8A30", fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Zonal Statistics per Patch", {
    x: 1.05, y: 0.95, w: 3.6, h: 0.55,
    fontSize: 15, bold: true, color: C.charcoal, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Tool", {
    x: 0.5, y: 1.6, w: 1.0, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("native:rasterlayerzonalstats", {
    x: 0.5, y: 1.85, w: 4.0, h: 0.35,
    fontSize: 10, bold: true, color: "7A8A30", fontFace: "Consolas"
  });
  slide.addText("Operation", {
    x: 0.5, y: 2.3, w: 1.5, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("Using the clumped raster as both the data layer and the zone definition, this computes statistics for each unique patch ID. The output is a GeoPackage (.gpkg) table.", {
    x: 0.5, y: 2.6, w: 4.0, h: 1.0,
    fontSize: 11, color: C.charcoal, fontFace: "Calibri"
  });
  slide.addText("Key output field:", {
    x: 0.5, y: 3.65, w: 3.8, h: 0.28,
    fontSize: 10, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.5, y: 3.95, w: 4.0, h: 0.5,
    fill: { color: "EBF0E8" }, line: { color: "C8D4C0", width: 1 }
  });
  slide.addText('m2 = area of each forest patch in square metres', {
    x: 0.5, y: 3.95, w: 4.0, h: 0.5,
    fontSize: 10, color: C.charcoal, fontFace: "Consolas",
    align: "center", valign: "middle"
  });
  slide.addText("One row per patch. Each row = one forest fragment.", {
    x: 0.5, y: 4.55, w: 4.0, h: 0.5,
    fontSize: 10, color: C.charcoal, fontFace: "Calibri", italic: true
  });

  // Right card — Step 6
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.2, y: 0.9, w: 4.4, h: 4.4,
    fill: { color: C.white }, line: { color: "D0D8C8", width: 1 },
    shadow: { type: "outer", blur: 5, offset: 2, angle: 135, color: "000000", opacity: 0.08 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.2, y: 0.9, w: 4.4, h: 0.08, fill: { color: C.deforest }, line: { color: C.deforest }
  });
  slide.addText("STEP 6", {
    x: 5.2, y: 0.95, w: 0.65, h: 0.55,
    fontSize: 11, bold: true, color: C.deforest, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Summary Statistics → CSV", {
    x: 5.9, y: 0.95, w: 3.6, h: 0.55,
    fontSize: 15, bold: true, color: C.charcoal, fontFace: "Cambria",
    align: "left", valign: "middle"
  });
  slide.addText("Tool", {
    x: 5.35, y: 1.6, w: 1.0, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("native:basicstatisticsforfields", {
    x: 5.35, y: 1.85, w: 4.1, h: 0.35,
    fontSize: 10, bold: true, color: C.deforest, fontFace: "Consolas"
  });
  slide.addText("Operation", {
    x: 5.35, y: 2.3, w: 1.5, h: 0.28, fontSize: 9, bold: true, color: C.muted, fontFace: "Calibri"
  });
  slide.addText("Aggregates the m2 field across all patches to produce a distribution summary. Output is a CSV named after the deforestation percentage (e.g. f_0.3.csv).", {
    x: 5.35, y: 2.6, w: 4.1, h: 0.9,
    fontSize: 11, color: C.charcoal, fontFace: "Calibri"
  });
  slide.addText("Statistics computed:", {
    x: 5.35, y: 3.55, w: 3.8, h: 0.28,
    fontSize: 10, bold: true, color: C.muted, fontFace: "Calibri"
  });
  const stats = ["Mean patch size", "Median", "Min / Max", "Std. Deviation", "Count"];
  stats.forEach((s, i) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: 5.35, y: 3.85 + i * 0.26, w: 0.26, h: 0.22,
      fill: { color: C.deforest }, line: { color: C.deforest }
    });
    slide.addText(s, {
      x: 5.7, y: 3.85 + i * 0.26, w: 3.6, h: 0.22,
      fontSize: 10, color: C.charcoal, fontFace: "Calibri", valign: "middle"
    });
  });
}

// ─── SLIDE 6: SUMMARY / ECOLOGY CONTEXT ──────────────────────────
{
  const slide = pres.addSlide();
  slide.background = { color: C.darkGreen };

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 10, h: 0.12, fill: { color: C.lightGreen }, line: { color: C.lightGreen }
  });

  slide.addText("Scientific Purpose & Context", {
    x: 0.5, y: 0.3, w: 9, h: 0.7,
    fontSize: 26, bold: true, color: C.white, fontFace: "Cambria"
  });

  // Two column cards
  const cards = [
    {
      title: "What the script measures",
      body: "Given a random spatial deforestation scenario at a specified intensity, the script quantifies the size distribution of remaining forest patches — a core metric in landscape ecology and biodiversity conservation."
    },
    {
      title: "Why patch size matters",
      body: "Larger, well-connected forest patches support more species and are more resilient to edge effects. Fragmentation into many small patches drives habitat loss even when total forest cover is unchanged."
    },
    {
      title: "Random baseline assumption",
      body: "Using a spatially random deforestation model provides a null-hypothesis baseline. Real-world deforestation is spatially clustered, so comparing real patterns to this random baseline reveals non-random processes."
    },
    {
      title: "Scalable by design",
      body: "Parameterised by pixel resolution and deforestation %, the script can be looped across many scenarios to build fragmentation response curves — essential for setting deforestation thresholds in policy."
    }
  ];

  cards.forEach((c, i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const x = 0.4 + col * 4.85;
    const y = 1.25 + row * 2.05;
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 4.5, h: 1.85,
      fill: { color: "FFFFFF", transparency: 88 },
      line: { color: C.lightGreen, width: 1 }
    });
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 0.08, h: 1.85, fill: { color: C.lightGreen }, line: { color: C.lightGreen }
    });
    slide.addText(c.title, {
      x: x + 0.2, y: y + 0.1, w: 4.2, h: 0.38,
      fontSize: 13, bold: true, color: C.lightGreen, fontFace: "Cambria"
    });
    slide.addText(c.body, {
      x: x + 0.2, y: y + 0.48, w: 4.2, h: 1.25,
      fontSize: 10.5, color: "D4E8D4", fontFace: "Calibri"
    });
  });

  // Bottom bar
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 5.3, w: 10, h: 0.325, fill: { color: "0D2218" }, line: { color: "0D2218" }
  });
  slide.addText("run_process.sh  ·  fragA Deforestation Simulation  ·  QGIS + GRASS GIS Pipeline", {
    x: 0.4, y: 5.3, w: 9.2, h: 0.325,
    fontSize: 9, color: "7AA87A", fontFace: "Calibri", valign: "middle"
  });
}

pres.writeFile({ fileName: "/home/claude/run_process_workflow.pptx" });
console.log("Done");
