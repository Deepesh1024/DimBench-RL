"""Question text for every DimBench-RFQ task kind, shared by the generator and the real-drawing set.

No CadQuery import, so the GPU machine can load it."""
TAIL = " Give only the JSON inside <answer></answer>."

Q = {
    "read_title": ('Read the title block and the notes of this drawing. JSON: {"title": str, "drawing_no": str, '
                   '"revision": str, "material": str, "finish": str, "general_tolerance": str, "scale": str, '
                   '"mass": str, "roughness": str, "projection": "first" or "third"}. '
                   'Use null for any field that is not on the drawing.'),
    "read_dims": ("List every value printed on a dimension line of this drawing, exactly as printed, including Ø, "
                  "tolerances and fits. Leave out hole and thread callouts, notes and the title block. A value "
                  "printed twice is listed twice. JSON: a list of strings."),
    "read_callouts": ("List every line of text attached to a leader arrow on this drawing (hole, thread, groove and "
                      "chamfer callouts), exactly as printed, one string per line. JSON: a list of strings."),
    "extract_holes": ('List every group of identical holes on this part. JSON: a list of {"kind": "plain", "tapped", '
                      '"cbore" or "csink", "count": int, "dia": drilled or clearance diameter in mm (null for tapped '
                      'holes), "thread": e.g. "M8x1.25" or null, "depth": "THRU" or the depth in mm (thread depth for '
                      'tapped holes), "cbore_dia": mm or null, "cbore_depth": mm or null, "csk_dia": mm or null, '
                      '"fit": e.g. "H7" or null, "pcd": bolt circle diameter in mm or null}.'),
    "extract_envelope": ('Is this a prismatic (milled) or a turned part, and what stock envelope does it need? JSON: '
                         '{"type": "prismatic", "length": mm, "width": mm, "height": mm} or '
                         '{"type": "turned", "length": mm, "max_dia": mm}.'),
    "extract_profile": ('Describe the turned profile of this shaft. JSON: {"segments": [{"dia": mm, "length": mm, '
                        '"tol": fit or tolerance as printed, or null}] from left to right as drawn, "thread": '
                        '{"size": e.g. "M16x1.5", "length": mm, "end": "left" or "right"} or null, "groove": '
                        '{"width": mm, "dia": mm, "x": mm from the left end to the groove} or null, "cross_hole": '
                        '{"dia": mm, "x": mm from the left end to the hole centre} or null}.'),
    # Changed on 13 Dec 2026 after the first NIST run: the earlier wording listed the types inside braces, and models
    # read them as JSON keys (RESULTS_GDT.md). The fields and their meaning are unchanged.
    "read_gdt": ('List every geometric tolerance (feature control frame) printed on this drawing, including any in the '
                 'notes. A frame with two lines gives one record per line. Answer with a JSON list holding one object '
                 'per frame line, each with exactly five keys: "type", "zone", "tol", "modifiers" and "datums". '
                 '"type" is one of position, profile_surface, profile_line, flatness, straightness, roundness, '
                 'cylindricity, perpendicularity, parallelism, angularity, circular_runout, total_runout, coaxiality, '
                 'symmetry. "zone" is "dia" if the tolerance has a diameter sign, "sph" for a spherical diameter, else '
                 'null. "tol" is the tolerance value as a number. "modifiers" lists the circled letters after the '
                 'value, e.g. ["M"], or []. "datums" lists the datum references in order as printed, e.g. '
                 '["A", "B(M)", "C"], or []. The format of one record: {"type": "parallelism", "zone": null, '
                 '"tol": 0.07, "modifiers": [], "datums": ["B"]}. List each frame once. Leave out notes such as '
                 '4X INDIVIDUALLY, projected zone heights and datum feature symbols.'),
}
DRAW = "This is a manufacturing drawing from a request for quotation."
