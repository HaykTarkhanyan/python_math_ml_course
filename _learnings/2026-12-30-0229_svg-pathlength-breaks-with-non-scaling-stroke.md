# SVG: `pathLength="1"` dashes go wrong with `non-scaling-stroke`

**Symptom** On the atlas map the red "walked" line (`pathLength="1"`, `stroke-dasharray: 1`, `stroke-dashoffset: 1 - share`) ran past the student's
stop, and a red piece stood at the end of the trail with nothing finished.

**Cause** With `vector-effect: non-scaling-stroke` Chrome computes dashes in screen pixels, not in units of the path, so the length given by
`pathLength` no longer fits.

**Fix** Leave `non-scaling-stroke` off a line whose dash means progress and scale its width by hand (`stroke-width: calc(var(--u) * 4.5px)`, with
`--u` = map units per pixel). Measured after the fix: line ends at (682, 205), the stop is at (680.5, 206.3).
