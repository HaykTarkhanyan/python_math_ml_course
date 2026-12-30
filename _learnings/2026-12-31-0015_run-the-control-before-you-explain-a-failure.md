# Run the control before you explain a failure

**Symptom.** In the tiny world model, plans of 20 moves carried out without looking solved 17 of 100 tables, plans of 8 moves 38. The slide already had the explanation: "the
imagination drifts, so long plans fail".

**What the control showed.** The same planner with a **perfect** simulator, which cannot drift, falls as well: 59 to 38. That drop comes from the search (20 moves are 40 numbers for 100
candidates). The gap between the two when both look again every 2 moves (58 against 70 at 8 moves, 64 against 90 at 20) is what the learned model costs. It is still not "the drift": the
simulator planner also measures distances with true positions instead of vectors (found by the Codex review; our first text called the gap drift).

**Consequence.** Two frames of L40 credited drift alone and were corrected; the practical shows the control.

**The same trap, twice more in this block.** JEPA with "stop the gradient" alone does not collapse in our toy (84%), so "the slow teacher prevents the collapse" needs the run without it. And
LeWorldModel's 74% on the Cube looks different next to random actions, which solve 48%.

**Rule.** A failure with a plausible cause needs one run in which that cause is switched off.
