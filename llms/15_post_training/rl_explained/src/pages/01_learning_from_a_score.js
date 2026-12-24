// Static chart; the values come from src/check_numbers.py ("spread of the first number").
bars(need("fig-spread"), { height: 230, min: 0, max: 5.6, ticks: [0, 1, 2, 3, 4, 5], label: "noise of one draw", ylabel: "scatter of one draw", groups: ["grades 1 and 0", "grades 11 and 10"],
  series: [{ name: "without baseline", color: C.red, values: [0.32, 4.90] }, { name: "with baseline", color: C.blue, values: [0.18, 0.18] }], fmt: v => v.toFixed(2), tickFmt: v => String(v), barMax: 90 });
