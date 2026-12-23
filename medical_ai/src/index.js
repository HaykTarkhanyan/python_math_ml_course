(function progress() {
  const boxes = Array.from(document.querySelectorAll("input[data-done]"));
  function show() {
    const n = boxes.filter(b => b.checked).length;
    need("progress-bar").style.width = (100 * n / Math.max(1, boxes.length)) + "%";
    need("progress-text").innerHTML = n ? `<b>${n} of ${boxes.length} pages finished.</b>` : `<b>${boxes.length} pages.</b> Tick a page when you finish it. The ticks stay in this browser.`;
  }
  document.addEventListener("medai-done", show);
  show();
})();
