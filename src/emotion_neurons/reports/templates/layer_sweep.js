for (const fig of document.querySelectorAll(".chart")) {
  const d = JSON.parse(fig.dataset.chart), svg = fig.querySelector("svg"), hit = fig.querySelector(".hit");
  const cross = fig.querySelector(".cross"), tip = fig.querySelector(".tip");
  const x0 = +hit.getAttribute("x"), w = +hit.getAttribute("width");
  hit.addEventListener("mousemove", e => {
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    const local = p.matrixTransform(svg.getScreenCTM().inverse());
    const at = (local.x - x0) / w * d.last;
    const i = d.ks.reduce((best, k, j) => Math.abs(k - at) < Math.abs(d.ks[best] - at) ? j : best, 0), k = d.ks[i];
    const cx = x0 + k * w / d.last;
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
    tip.innerHTML = `layers ${k} to ${d.last}<br>` + d.names.map((n, s) =>
      `<i style="background:var(--series-${s + 1})"></i>${n}: ${d.values[s][i].toFixed(3)}`).join("<br>")
      + (k === 0 && d.random.length ? "<br>random control:<br>" + d.names.map((n, i) =>
      `<i style="background:var(--series-${i + 1})"></i>${n}: ${d.random[i].toFixed(3)}`).join("<br>") : "");
    const box = fig.getBoundingClientRect();
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX - box.left + 12, box.width - tip.offsetWidth) + "px";
    tip.style.top = (e.clientY - box.top + 12) + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}
