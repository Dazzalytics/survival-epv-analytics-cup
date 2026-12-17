(function(){
const DATA = JSON.parse(document.getElementById("play-data").textContent);
const BY = {}; DATA.forEach(p => BY[p.id] = p);
const NS = "http://www.w3.org/2000/svg";
const el = (t, a = {}, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const txt = (p, x, y, s, a = {}) => { const t = el("text", Object.assign({x, y}, a), p); t.textContent = s; return t; };
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const HX = 45.93;                                  // half-court length (ft); offense hoop at x = -40.76 after orientation
const P = (x, y) => [250 + y * 10, (x + HX) * 10];  // court ft -> board px (hoop at top)
const FT = 10;

/* ---------- play configuration: roles, key frames and captions ---------- */
const CFG = {
 "switch-miss": {
   title: "Same look, missed: Campazzo against a switched big",
   roles: {34982: "H", 36019: "S", 59122: "h", 59118: "s"},
   keys: [
     {f: 70392, step: "1 · The switch", title: "Tavares screens, the defenders swap",
      text: "<b>Tavares (#22)</b> screens for <b>Campazzo (#7)</b>. Instead of fighting over, <b>Huertas</b> and <b>Shermadini</b> switch: Shermadini, a big, now has Campazzo; Huertas takes Tavares.",
      arrows: [34982, 59118, 59122, 36019]},
     {f: 70414, step: "2 · Attack", title: "Campazzo drives at the big",
      text: "Campazzo puts the ball on the floor straight away, going downhill at Shermadini.",
      arrows: [34982, 59118]},
     {f: 70470, step: "3 · The shot", title: "A good look that doesn't fall",
      text: "Layup from 3.6 ft with a shot quality of <b>59%</b>, a good look by any standard. Shermadini contests from <b>3.8 ft</b>. <b>Missed.</b> The model rated the possession at its peak here; the finishing let it down, the pattern we see across the season after switches.",
      only: [34982, 59118], lines: [[34982, 59118]]}
   ]},
 "hunt": {
   title: "Hunting the mismatch: Rousselle isolates the switched big",
   roles: {59220: "H", 25326: "S", 59183: "h", 18503: "s"},
   keys: [
     {f: 132019, step: "1 · The switch", title: "Golden switches onto the guard",
      text: "<b>Aurrecoechea (#15)</b> screens for <b>Rousselle (#2)</b> with 8 seconds on the shot clock. Manresa switch: <b>Golden (#33)</b>, a big, picks up Rousselle.",
      arrows: [59220, 18503, 59183, 25326]},
     {f: 132111, step: "2 · The hunt", title: "Clear out and go one-on-one",
      text: "Instead of attacking straight away, Rousselle holds the ball and isolates Golden. <b>3.7 seconds</b> pass between the switch and the isolation; the shot clock is down to <b>4.3</b>.",
      arrows: [59220, 18503]},
     {f: 132141, step: "3 · The shot", title: "A tough step-back, blocked",
      text: "After six dribbles Rousselle settles for a step-back three from the corner: shot quality just <b>27%</b>. Golden is <b>4.0 ft</b> away and <b>blocks</b> it. The hunt burned the clock and produced a poor look.",
      only: [59220, 18503], lines: [[59220, 18503]]}
   ]},
 "attack": {
   title: "Attacking the switch: Montero punishes it in 1.5 seconds",
   roles: {59144: "H", 59143: "S", 59123: "h", 59126: "s"},
   keys: [
     {f: 33370, step: "1 · First screen", title: "Málaga go over and show",
      text: "<b>Sako (#12)</b> screens for <b>Montero (#8)</b>. Diaz fights over and Sulejmanovic shows: no switch yet.",
      arrows: [59144, 59123, 59126]},
     {f: 33425, step: "2 · Re-screen, switch", title: "Sulejmanovic switches onto Montero",
      text: "Sako sets the screen again and this time Málaga switch: <b>Sulejmanovic (#19)</b>, a big, is now on Montero.",
      arrows: [59144, 59126, 59123, 59143]},
     {f: 33462, step: "3 · The shot", title: "Straight into the shot",
      text: "<b>1.5 seconds</b> after the switch, Montero rises for a step-back three over the big: shot quality <b>42%</b>, Sulejmanovic <b>5.7 ft</b> away. <b>Made.</b> No hunting, no wasted clock.",
      only: [59144, 59126], lines: [[59144, 59126]]}
   ]},
 "late-closeout": {
   title: "Late closeout: Kurucs arrives from 20 feet",
   roles: {59205: "C", 59105: "D", 31739: "P"},
   keys: [
     {f: 3275, step: "1 · The swing", title: "The ball swings to Yusta",
      text: "Bell-Haynes moves the ball toward <b>Yusta (#4)</b> on the wing. His defender <b>Kurucs (#47)</b> is 25 ft away, helping inside.",
      arrows: [59105], rings: [[59205, 9]]},
     {f: 3290, step: "2 · The catch", title: "20.6 ft at the catch",
      text: "Yusta catches with Kurucs still <b>20.6 ft</b> away, far outside the 9 ft break-even ring. When he rises to shoot, the model's EPV jumps from 0.92 to 1.17.",
      lines: [[59205, 59105]], rings: [[59205, 9]], arrows: [59105]},
     {f: 3317, step: "3 · The shot", title: "Catch-and-shoot three",
      text: "Kurucs only gets to <b>6.5 ft</b> by the release. Catch-and-shoot three, shot quality <b>41%</b>. <b>Made.</b> Arriving late is what the closeout rule prices: about +0.2 to +0.3 points per closeout beyond 12 ft.",
      only: [59205, 59105], lines: [[59205, 59105]]}
   ]},
 "tight-closeout": {
   title: "Closeout on time: Campazzo takes the shot away",
   roles: {34854: "C", 34982: "D"},
   keys: [
     {f: 79200, step: "1 · The swing", title: "Mills is the target",
      text: "The ball swings to <b>Mills (#88)</b>. <b>Campazzo (#7)</b> starts his closeout 8.4 ft away.",
      arrows: [34982], rings: [[34854, 9]]},
     {f: 79217, step: "2 · The catch", title: "5.6 ft at the catch",
      text: "Campazzo is <b>5.6 ft</b> from Mills when the ball arrives, inside the 9 ft break-even ring. No clean shot.",
      lines: [[34854, 34982]], rings: [[34854, 9]], arrows: [34982]},
     {f: 79237, step: "3 · The result", title: "Shot denied, possession stalls",
      text: "Campazzo is on top of him (<b>1.2 ft</b>). Mills passes on. Tenerife never find another good look: the possession ends in a <b>shot-clock violation</b> and EPV falls from 1.14 to 0.89.",
      only: [34854, 34982], lines: [[34854, 34982]]}
   ]},
 "under-three": {
   title: "Under the screen: Perry pulls up for three",
   roles: {59213: "H", 59127: "S", 446: "h", 59143: "s"},
   keys: [
     {f: 2875, step: "1 · The screen", title: "Taylor goes under",
      text: "<b>Balcerowski (#2)</b> screens for <b>Perry (#55)</b> at the top. <b>Taylor (#1)</b> goes under the screen and Sako stays back (soft), protecting the paint.",
      arrows: [59213, 446, 59143]},
     {f: 2920, step: "2 · The shot", title: "Room for the pull-up",
      text: "Perry uses the space for a step-back three: shot quality <b>37%</b>, the closest defender <b>3.8 ft</b> away. <b>Made.</b> Going under protects the rim and concedes this shot, which is why under gives up the most threes.",
      only: [59213], lines: [[59213, 59142]]}
   ]},
 "pair-slow": {
   title: "Same distance, slow approach: Rodriguez Olivera gets the shot off",
   roles: {59208: "C", 58771: "D", 35222: "P"},
   keys: [
     {f: 64885, step: "1 · The pass", title: "Robinson swings it to the corner",
      text: "<b>Robinson (#00)</b> passes to <b>Rodriguez Olivera (#15)</b> in the left corner. His defender <b>Andric (#37)</b> is 12.1 ft away and barely moving.",
      arrows: [58771, 59208], rings: [[59208, 9]]},
     {f: 64890, step: "2 · The catch", title: "11.6 ft, closing at about 3 ft/s",
      text: "At the catch Andric is <b>11.6 ft</b> away, outside the 9 ft ring, and has made up only half a foot. A slow approach.",
      lines: [[59208, 58771]], rings: [[59208, 9]], arrows: [58771]},
     {f: 64910, step: "3 · The shot", title: "Catch-and-shoot three",
      text: "Andric gets to <b>7.9 ft</b> by the release. Open catch-and-shoot three, shot quality <b>43%</b>. <b>Made.</b> EPV across the closeout: <b>+0.41</b>.",
      only: [59208, 58771], lines: [[59208, 58771]]}
   ]},
 "pair-hard": {
   title: "Same distance, hard approach: Taylor runs Webb off the line",
   roles: {35326: "C", 446: "D", 59213: "P"},
   keys: [
     {f: 140080, step: "1 · The pass", title: "Perry kicks it to the corner",
      text: "<b>Perry (#55)</b> kicks out to <b>Webb (#3)</b> in the right corner. <b>Taylor (#1)</b> starts 18.6 ft away and sprints at him.",
      arrows: [446, 35326], rings: [[35326, 9]]},
     {f: 140100, step: "2 · The catch", title: "11.4 ft, closing at about 9 ft/s",
      text: "At the catch Taylor is <b>11.4 ft</b> away, the same distance as the slow closeout, but arriving at full speed: 7 ft made up in 0.8 s.",
      lines: [[35326, 446]], rings: [[35326, 9]], arrows: [446, 35326]},
     {f: 140122, step: "3 · The decision", title: "Run off the line: a drive, not a shot",
      text: "Taylor is on top of him (<b>2.8 ft</b>), so Webb puts it on the floor instead of shooting. He drives into the help and his layup, contested by Reuvers from 2.4 ft, is <b>missed</b>. EPV across the closeout: <b>+0.05</b>, against +0.41 for the slow closeout.",
      only: [35326, 446], lines: [[35326, 446]], arrows: [35326, 446]}
   ]}
};
const ROLE_NAME = {H: "handler", S: "screener", h: "H's defender", s: "S's defender", C: "catcher", D: "closing defender", P: "passer"};

/* ---------- helpers ---------- */
function court(svg) {
  el("rect", {x: -40, y: -40, width: 580, height: 520, class: "court-bg"}, svg);
  el("rect", {x: 170, y: 0, width: 160, height: 190, class: "court-paint"}, svg);
  el("rect", {x: 170, y: 0, width: 160, height: 190, class: "cl"}, svg);
  el("circle", {cx: 250, cy: 190, r: 59, class: "cl"}, svg);
  el("path", {d: "M34 0 V99 A221 221 0 0 0 466 99 V0", class: "cl"}, svg);
  el("path", {d: "M209 52 A41 41 0 0 0 291 52", class: "cl"}, svg);
  el("line", {x1: 220, y1: 40, x2: 280, y2: 40, class: "cl"}, svg);
  el("path", {d: "M191 459 A59 59 0 0 1 309 459", class: "cl"}, svg);
  el("line", {x1: 0, y1: 459, x2: 500, y2: 459, class: "cl"}, svg);
  el("circle", {cx: 250, cy: 52, r: 7.5, fill: "none", stroke: css("--ball"), "stroke-width": 2.5}, svg);
}
function defs(svg, k) {
  const d = el("defs", {}, svg);
  [["o", "--off"], ["d", "--def"]].forEach(([n, c]) => {
    const m = el("marker", {id: n + k, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto"}, d);
    el("path", {d: "M0 0 L10 5 L0 10 z", fill: css(c)}, m);
  });
}
function nearest(play, f) { let b = 0, bd = 1e9; play.frames.forEach((fr, i) => { const dd = Math.abs(fr.f - f); if (dd < bd) { bd = dd; b = i; } }); return b; }
function pos(fr, pid) { const p = fr.p.find(q => q[0] == pid); return p ? P(p[1], p[2]) : null; }
function epvAt(play, f) { let b = play.epv[0]; play.epv.forEach(e => { if (Math.abs(e[0] - f) < Math.abs(b[0] - f)) b = e; }); return b ? b[1] : null; }
function distFt(fr, a, b) { const A = fr.p.find(q => q[0] == a), B = fr.p.find(q => q[0] == b); return A && B ? Math.hypot(A[1] - B[1], A[2] - B[2]) : null; }
function drawPlayers(g, play, fr, roles, opts = {}) {
  const labels = [];
  fr.p.forEach(([pid, x, y]) => {
    const [px, py] = P(x, y); if (py > 480 || py < -40) return;
    const info = play.players[pid] || {}; const off = info.off; const role = roles[pid];
    const key = role !== undefined;
    const c = el("circle", {cx: px, cy: py, r: key ? 13 : 11, fill: off ? css("--off") : css("--surface"), stroke: off ? css("--off") : css("--def"), "stroke-width": key ? 3 : 2, opacity: key || !opts.dim ? 1 : .55}, g);
    txt(g, px, py + 4, info.jersey || "", {"text-anchor": "middle", style: `font:600 11px ${css("--f-body")};fill:${off ? css("--surface") : css("--def")}`});
    if (key && (!opts.only || opts.only.includes(+pid))) labels.push({px, py, lab: `${role} · ${info.name}`, off});
  });
  // place key labels: try above, below, right, left; skip spots that overlap labels already placed
  const boxes = [];
  labels.forEach(L => {
    const w = L.lab.length * 6.6, h = 13;
    const cands = [[L.px - w / 2, L.py - 32], [L.px - w / 2, L.py + 18], [L.px + 16, L.py - 7], [L.px - 16 - w, L.py - 7], [L.px - w / 2, L.py - 46], [L.px - w / 2, L.py + 32]];
    let pick = cands[0];
    for (const c of cands) { if (!boxes.some(B => c[0] < B[0] + B[2] && c[0] + w > B[0] && c[1] < B[1] + B[3] && c[1] + h > B[1])) { pick = c; break; } }
    boxes.push([pick[0], pick[1], w, h]);
    txt(g, pick[0], pick[1] + 11, L.lab, {style: `font:600 12px ${css("--f-body")};fill:${L.off ? css("--off") : css("--def")};paint-order:stroke;stroke:${css("--court")};stroke-width:4px`});
  });
  if (fr.b) { const [bx, by] = P(fr.b[0], fr.b[1]); if (by <= 470) el("circle", {cx: bx, cy: by, r: 5 + Math.min(fr.b[2], 12) * .25, fill: css("--ball"), stroke: css("--surface"), "stroke-width": 1.5}, g); }
}
function drawBoard(host, play, key, roles, k) {
  const i = nearest(play, key.f); const fr = play.frames[i];
  const svg = el("svg", {viewBox: "0 0 500 470", role: "img", "aria-label": key.title}, host); court(svg); defs(svg, k);
  // zoom the board onto the action: role players, ball, arrow ends, rings
  const pts = [];
  Object.keys(roles).forEach(pid => { const q = pos(fr, pid); if (q) pts.push(q); const q2 = pos(play.frames[Math.min(i + 12, play.frames.length - 1)], pid); if (q2 && (key.arrows || []).includes(+pid)) pts.push(q2); });
  (key.lines || []).flat().forEach(pid => { const q = pos(fr, pid); if (q) pts.push(q); });
  (key.rings || []).forEach(([pid, r]) => { const q = pos(fr, pid); if (q) { pts.push([q[0] - r * FT, q[1] - r * FT]); pts.push([q[0] + r * FT, q[1] + r * FT]); } });
  if (fr.b) pts.push(P(fr.b[0], fr.b[1]));
  pts.push([250, 52]);                                   // keep the hoop in view
  let x0 = Math.min(...pts.map(p => p[0])) - 60, x1 = Math.max(...pts.map(p => p[0])) + 60, y0 = Math.min(...pts.map(p => p[1])) - 50, y1 = Math.max(...pts.map(p => p[1])) + 70;
  let w = Math.max(x1 - x0, 300), h = Math.max(y1 - y0, w * 0.94); w = Math.max(w, h / 0.94); h = w * 0.94;
  let cx = (x0 + x1) / 2, cy = (y0 + y1) / 2; x0 = Math.max(-30, Math.min(cx - w / 2, 530 - w)); y0 = Math.max(-30, Math.min(cy - h / 2, 480 - h));
  svg.setAttribute("viewBox", `${x0.toFixed(0)} ${y0.toFixed(0)} ${w.toFixed(0)} ${h.toFixed(0)}`);
  const VB = {x0, y0, w, h};
  (key.rings || []).forEach(([pid, r]) => { const q = pos(fr, pid); if (q) { el("circle", {cx: q[0], cy: q[1], r: r * FT, fill: "none", stroke: css("--key"), "stroke-width": 2, "stroke-dasharray": "6 5"}, svg); txt(svg, q[0] + r * FT * .72, q[1] - r * FT * .72, `${r} ft`, {style: `font:600 11px ${css("--f-mono")};fill:${css("--key")}`}); } });
  const ahead = Math.min(i + 12, play.frames.length - 1);    // ~1 s ahead (12 frames at 12.5 fps)
  (key.arrows || []).forEach(pid => {
    const pts = []; for (let j = i; j <= ahead; j++) { const q = pos(play.frames[j], pid); if (q) pts.push(q); }
    if (pts.length > 2 && Math.hypot(pts[pts.length - 1][0] - pts[0][0], pts[pts.length - 1][1] - pts[0][1]) > 14) {
      const off = (play.players[pid] || {}).off;
      el("path", {d: "M" + pts.map(p => p.join(" ")).join(" L"), fill: "none", stroke: css(off ? "--off" : "--def"), "stroke-width": 2.5, "stroke-linecap": "round", "marker-end": `url(#${off ? "o" : "d"}${k})`, opacity: .9}, svg);
    }
  });
  const g = el("g", {}, svg); drawPlayers(g, play, fr, roles, {dim: true, only: key.only});
  (key.lines || []).forEach(([a, b]) => {
    const A = pos(fr, a), B = pos(fr, b), d = distFt(fr, a, b); if (!A || !B) return;
    el("line", {x1: A[0], y1: A[1], x2: B[0], y2: B[1], stroke: css("--key"), "stroke-width": 2, "stroke-dasharray": "4 3"}, svg);
    const mx_ = (A[0] + B[0]) / 2, my_ = (A[1] + B[1]) / 2, L = Math.hypot(B[0] - A[0], B[1] - A[1]) || 1, nx = -(B[1] - A[1]) / L, ny = (B[0] - A[0]) / L;
    txt(svg, mx_ + nx * 22, my_ + ny * 22 + 4, `${d.toFixed(1)} ft`, {"text-anchor": "middle", style: `font:700 13px ${css("--f-mono")};fill:${css("--key")};paint-order:stroke;stroke:${css("--court")};stroke-width:4px`});
    if (false) txt(svg, 0, 0, "", {style: `font:600 12px ${css("--f-mono")};fill:${css("--key")};paint-order:stroke;stroke:${css("--court")};stroke-width:4px`});
  });
  const e = epvAt(play, fr.f);
  const sc = fr.sc != null ? `shot clock ${fr.sc.toFixed(1)}` : "";
  const fs = Math.max(12, VB.w / 30);
  el("rect", {x: VB.x0 + 6, y: VB.y0 + VB.h - fs * 2.2, width: fs * 17, height: fs * 1.8, rx: 6, fill: css("--surface"), opacity: .92}, svg);
  txt(svg, VB.x0 + 6 + fs * .6, VB.y0 + VB.h - fs * .9, `EPV ${e != null ? e.toFixed(2) : "–"}   ${sc}`, {style: `font:600 ${fs.toFixed(1)}px ${css("--f-mono")};fill:${css("--fg")}`});
}

/* ---------- viewer ---------- */
function buildViewer(host, play, cfg, k) {
  const wrap = document.createElement("div"); wrap.className = "viewer"; host.appendChild(wrap);
  const left = document.createElement("div"); left.style.minWidth = "0"; wrap.appendChild(left);
  const right = document.createElement("div"); right.style.minWidth = "0"; wrap.appendChild(right);
  const svg = el("svg", {viewBox: "0 -30 500 500", role: "img", "aria-label": "Play viewer"}, left); court(svg);
  const trails = el("g", {}, svg); const layer = el("g", {}, svg);
  const hud = el("text", {x: 12, y: 455, style: `font:600 12px ${css("--f-mono")};fill:${css("--fg")}`}, svg);
  const ctr = document.createElement("div"); ctr.className = "controls"; left.appendChild(ctr);
  const bPlay = document.createElement("button"); bPlay.textContent = "▶ Play"; bPlay.setAttribute("aria-label", "Play or pause");
  const bSpeed = document.createElement("button"); bSpeed.textContent = "1×";
  const sl = document.createElement("input"); sl.type = "range"; sl.min = 0; sl.max = play.frames.length - 1; sl.value = 0; sl.setAttribute("aria-label", "Scrub through the play"); sl.id = "scrub-" + play.id;
  const ro = document.createElement("span"); ro.className = "readout";
  ctr.append(bPlay, bSpeed, sl, ro);
  // EPV chart
  const ch = el("svg", {viewBox: "0 0 420 170", class: "chart", role: "img", "aria-label": "EPV through the play"}, right);
  const f0 = play.frames[0].f, f1 = play.frames[play.frames.length - 1].f;
  const ev = play.epv.filter(e => e[0] >= f0 && e[0] <= f1);
  const vals = ev.map(e => e[1]); const mn = Math.min(0.8, ...vals) - .02, mx = Math.max(1.4, ...vals) + .02;
  const X = f => 40 + 365 * (f - f0) / (f1 - f0), Y = v => 14 + 120 * (mx - v) / (mx - mn);
  [mn, 1.0, 1.2, mx].forEach(v => { if (v < mn || v > mx) return; el("line", {x1: 40, x2: 405, y1: Y(v), y2: Y(v), class: "ax"}, ch); txt(ch, 34, Y(v) + 4, v.toFixed(1), {"text-anchor": "end"}); });
  txt(ch, 40, 166, "EPV (expected points) through the play", {});
  if (ev.length) el("path", {d: "M" + ev.map(e => `${X(e[0])} ${Y(e[1])}`).join(" L"), fill: "none", stroke: css("--key"), "stroke-width": 2.5}, ch);
  const events = [];
  (play.ev.picks || []).forEach(e => events.push({f: e.frame, label: `Screen: ${e.bhrDefType}${e.bhrDefType === "switch" ? "" : " / " + e.scrDefType}`}));
  (play.ev.isolations || []).forEach(e => events.push({f: e.startFrame, label: "Isolation starts"}));
  (play.ev.posts || []).forEach(e => events.push({f: e.startFrame, label: "Post-up starts"}));
  (play.ev.closeouts || []).forEach(e => events.push({f: e.touchFrame, label: `Catch: closer ${e.touchDistance.toFixed(1)} ft away`}));
  (play.ev.shots || []).forEach(e => events.push({f: e.startFrame, label: `Shot: ${e.three ? "3" : "2"}-pt, quality ${Math.round(e.shotQuality)}%, ${e.outcome ? "made" : (e.blocked ? "blocked" : "missed")}`}));
  events.sort((a, b) => a.f - b.f);
  events.forEach(e => { if (e.f < f0 || e.f > f1) return; el("line", {x1: X(e.f), x2: X(e.f), y1: 14, y2: 134, stroke: css("--muted"), "stroke-dasharray": "3 3"}, ch); });
  const cur = el("line", {x1: 40, x2: 40, y1: 10, y2: 138, stroke: css("--fg"), "stroke-width": 1.5}, ch);
  const dot = el("circle", {cx: 40, cy: 0, r: 4.5, fill: css("--key")}, ch);
  const ul = document.createElement("ul"); ul.className = "evlist"; right.appendChild(ul);
  events.forEach(e => { if (e.f < f0 || e.f > f1) return; const li = document.createElement("li"); const fr = play.frames[nearest(play, e.f)];
    li.innerHTML = `<span class="t">${fr.sc != null ? "SC " + fr.sc.toFixed(1) : "—"}</span><span>${e.label}</span>`; li.tabIndex = 0;
    li.addEventListener("click", () => { stop(); show(nearest(play, e.f)); }); li.addEventListener("keydown", ev2 => { if (ev2.key === "Enter") { stop(); show(nearest(play, e.f)); } }); ul.appendChild(li); });
  const lg = document.createElement("div"); lg.className = "legend";
  lg.innerHTML = Object.entries(cfg.roles).map(([pid, r]) => `<span><b>${r}</b> ${ROLE_NAME[r]}: ${(play.players[pid] || {}).name || pid}</span>`).join("") + `<span>Click an event to jump to it</span>`;
  right.appendChild(lg);
  let i = 0, timer = null, speed = 1;
  function show(j) {
    i = Math.max(0, Math.min(play.frames.length - 1, j)); sl.value = i; const fr = play.frames[i];
    while (layer.firstChild) layer.removeChild(layer.firstChild); while (trails.firstChild) trails.removeChild(trails.firstChild);
    Object.keys(cfg.roles).forEach(pid => { const pts = []; for (let q = Math.max(0, i - 12); q <= i; q++) { const pp = pos(play.frames[q], pid); if (pp) pts.push(pp); }
      if (pts.length > 1) el("path", {d: "M" + pts.map(p => p.join(" ")).join(" L"), fill: "none", stroke: css((play.players[pid] || {}).off ? "--off" : "--def"), "stroke-width": 2, opacity: .35}, trails); });
    drawPlayers(layer, play, fr, cfg.roles, {dim: true});
    const e = epvAt(play, fr.f); hud.textContent = `EPV ${e != null ? e.toFixed(2) : "–"}   ${fr.sc != null ? "shot clock " + fr.sc.toFixed(1) : ""}`;
    ro.textContent = `${((fr.f - f0) / 25).toFixed(1)} s`;
    const x = X(fr.f); cur.setAttribute("x1", x); cur.setAttribute("x2", x); if (e != null) { dot.setAttribute("cx", x); dot.setAttribute("cy", Y(e)); }
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } bPlay.textContent = "▶ Play"; }
  function play_() { if (timer) return stop(); if (i >= play.frames.length - 1) show(0); bPlay.textContent = "❚❚ Pause";
    timer = setInterval(() => { if (i >= play.frames.length - 1) return stop(); show(i + 1); }, 80 / speed); }
  bPlay.addEventListener("click", play_);
  bSpeed.addEventListener("click", () => { speed = speed === 1 ? 0.5 : speed === 0.5 ? 2 : 1; bSpeed.textContent = speed + "×"; if (timer) { clearInterval(timer); timer = null; play_(); } });
  sl.addEventListener("input", () => { stop(); show(+sl.value); });
  show(nearest(play, cfg.keys[0].f));
}

/* ---------- render ---------- */
function render() {
  Object.entries(CFG).forEach(([id, cfg], n) => {
    const host = document.getElementById("play-" + id); if (!host) return; host.innerHTML = "";
    const play = BY[id];
    const head = document.createElement("div"); head.className = "play-head";
    head.innerHTML = `<h3>${cfg.title}</h3><span class="meta">${play.off} vs ${play.de} · Q${play.period} · ${play.pts} pts · game ${play.gid}</span>`;
    host.appendChild(head);
    const grid = document.createElement("div"); grid.className = "grid g3"; grid.style.marginTop = "12px"; host.appendChild(grid);
    cfg.keys.forEach((key, j) => {
      const fd = document.createElement("div"); fd.className = "frame"; grid.appendChild(fd);
      const s = document.createElement("div"); s.className = "step"; s.textContent = key.step; fd.appendChild(s);
      const h = document.createElement("h4"); h.textContent = key.title; fd.appendChild(h);
      drawBoard(fd, play, key, cfg.roles, `${n}_${j}`);
      const p = document.createElement("p"); p.innerHTML = key.text; fd.appendChild(p);
    });
    buildViewer(host, play, cfg, n);
  });
}
render();
let rt = null;
const rerender = () => { clearTimeout(rt); rt = setTimeout(render, 50); };
try { matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerender); } catch (e) {}
new MutationObserver(rerender).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
})();
