for (const fig of document.querySelectorAll(".chart")) {
  const d = JSON.parse(fig.dataset.chart), svg = fig.querySelector("svg"), hit = fig.querySelector(".hit");
  const cross = fig.querySelector(".cross"), tip = fig.querySelector(".tip");
  const left = +hit.dataset.left, span = +hit.dataset.span, last = +hit.dataset.last, starts = JSON.parse(hit.dataset.starts);
  hit.addEventListener("mousemove", e => {
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    const local = p.matrixTransform(svg.getScreenCTM().inverse());
    const at = (local.x - left) / span * last;
    const k = starts.reduce((a, b) => Math.abs(b - at) < Math.abs(a - at) ? b : a);
    const cx = left + k * span / last;
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
    tip.innerHTML = `layers ${k} to ${last}<br>` + Object.entries(d).map(([n, v]) => `${n}: ${(+v[k]).toFixed(3)}`).join("<br>");
    const box = fig.getBoundingClientRect();
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX - box.left + 12, box.width - tip.offsetWidth) + "px";
    tip.style.top = (e.clientY - box.top + 12) + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}
