// Static chart: number of right answers times the advantage of a right answer, in a group of 8 (src/check_numbers.py, "how much a group teaches").
bars(need("fig-group"), { height: 240, min: 0, max: 4.6, ticks: [0, 1, 2, 3, 4], label: "how much a group teaches", ylabel: "total praise", groups: ["0", "1", "2", "3", "4", "5", "6", "7", "8 right"],
  series: [{ name: "group of 8 answers", color: C.blue, values: [0, 1, 2, 3, 4, 5, 6, 7, 8].map(k => { const m = k / 8, s = Math.sqrt(m * (1 - m)); return s ? k * (1 - m) / s : 0; }) }], fmt: v => v.toFixed(2), tickFmt: v => String(v), barMax: 60 });
