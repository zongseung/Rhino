const stages = [
    ["gpu0", "GPU 0", "0–19"],
    ["gpu1", "GPU 1", "20–26"],
    ["A", "Mac A", "27–30"],
    ["C", "Mac C", "31–34"],
    ["B", "Mac B", "35–42"],
];
const el = (id) => document.getElementById(id);
const gpu = (id) => id.startsWith("gpu");
const backend = (id) => (gpu(id) ? "cuda" : "metal");
const hardware = (id) => (gpu(id) ? "RTX 5060 Ti" : "Mac mini M4");
const fmt = (n) => n.toLocaleString("en-US");
const gib = (n) => (n / 1024).toFixed(2);
const clock = (time) => new Date(time * 1000).toLocaleTimeString("en-GB", { hour12: false });
const svg = (path) => `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${path}</svg>`;
const icon = {
    pause: svg('<path stroke-width="3" d="M8 6v12M16 6v12"/>'),
    play: svg('<path d="M6 4l13 8-13 8z"/>'),
    moon: svg('<path d="M21 13A9 9 0 0111 3a7 7 0 0010 10z"/>'),
    sun: svg('<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1"/>'),
    close: svg('<path d="M6 6l12 12M18 6L6 18"/>'),
    arrow: svg('<path d="M9 6l6 6-6 6"/>'),
    gpu: svg('<rect x="2" y="5" width="20" height="13" rx="2"/><circle cx="8" cy="11.5" r="3"/><circle cx="16" cy="11.5" r="3"/><path d="M6 18v2h9v-2"/>'),
    mac: svg('<rect x="2" y="4" width="20" height="16" rx="4"/><path d="M2 13h20M6 16.5h3m8 0h.1"/>'),
    chip: svg('<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/><rect x="10" y="10" width="4" height="4"/>'),
    pulse: svg('<path d="M2 12h5l3-8 4 16 3-8h5"/>'),
    time: svg('<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>'),
};
// Draw at native pixel resolution. Integral coordinates keep all edges crisp.
function sprite(canvas, kind) {
    const ctx = canvas.getContext("2d");
    const ink = "#21252b", grey = "#606875", light = "#dfe5e9", orange = "#ff672d";
    function box(x, y, w, h, c) {
        ctx.fillStyle = c;
        ctx.fillRect(x, y, w, h);
    }
    if (kind === "rhino") {
        const pixels = [
            "                   ##   ##",
            "                  #oo###oo#",
            "       #########  #oooooo#     #",
            "     ##ooooooooo###oyyyyoo#   ##",
            "    #oyyyyyyooooooooyoooooo###w#",
            "   #oyooooooooooooooo#o#ooo#www#",
            " ###ooooooooooooooooo#oooo#www#",
            "# #oooooooooooooooooooooo#wwww#",
            "# #ooooooooooooooooooooooo####o#",
            "  #rooooooooooooooooooooooooooo#",
            "  #rroooooooooooorroooooooo#ooo#",
            "   #rrooooooorrorroorooooooooo#",
            "   #roo###rrrr#roo#rr#########",
            "   #roo#rr#### #oo#rr#",
            "   #roo#rr#    #oo#rr#",
            "   ########    #######",
        ];
        const palette = {
            "#": ink,
            o: orange,
            y: "#ffab54",
            r: "#da4621",
            w: "#fffaf2",
        };
        pixels.forEach((row, y) => [...row].forEach((c, x) => {
            if (palette[c])
                box(x + 1, y + 4, 1, 1, palette[c]);
        }));
        return;
    }
    // Orthographic miniature with a stepped top plane and matching contact shadow.
    const metal = kind === "metal";
    const left = metal ? 14 : 4, width = metal ? 48 : 68, top = metal ? 8 : 10;
    const height = metal ? 16 : 30, depth = metal ? 19 : 6;
    const front = top + depth;
    for (let y = 0; y < 6; y++)
        box(left + 3 + Math.abs(y - 3) * 2, 46 + y, width - 2 - Math.abs(y - 3) * 4, 1, "#141e3022");
    const inset = (y, h) => Math.max(0, 3 - Math.min(y, h - 1 - y));
    for (let y = 0; y < depth; y++) {
        const dx = Math.ceil((depth - y) * 0.45);
        box(left + dx, top + y, width - 2 * dx, 1, ink);
        if (y >= 2)
            box(left + dx + 2, top + y, width - 2 * dx - 4, 1, metal ? "#ebedf1" : "#939ba5");
    }
    for (let y = 0; y < height; y++) {
        const i = inset(y, height);
        const x = left + i, w = width - 2 * i;
        box(x, front + y, w, 1, ink);
        if (y > 1 && y < height - 2) {
            box(x + 2, front + y, w - 4, 1, metal ? "#a4acb8" : "#3f4754");
            box(x + 4, front + y, w - 8, 1, metal ? "#cdd2da" : "#646e7c");
            box(x + 6, front + y, w - 12, 1, metal ? light : "#525b69");
            box(x + 2, front + y, 2, 1, metal ? "#f6f9fc" : "#919ba8");
        }
    }
    if (metal) {
        box(20, 43, 36, 2, ink);
        box(23, 45, 30, 1, grey);
        box(19, 29, 38, 1, "#fff");
        box(21, 11, 34, 1, "#fff");
        box(22, 35, 5, 2, ink);
        box(29, 35, 5, 2, ink);
        box(46, 35, 2, 2, "#ffffff");
        box(52, 34, 3, 3, ink);
        box(36, 16, 5, 5, grey);
        box(35, 17, 7, 3, grey);
        box(39, 14, 2, 1, grey);
        box(41, 17, 1, 2, "#ebedf1");
    }
    else {
        box(12, 12, 52, 2, grey);
        for (let x = 14; x <= 62; x += 3)
            box(x, 12, 1, 2, ink);
        box(4, 16, 2, 31, ink);
        box(1, 15, 5, 2, ink);
        box(6, 19, 1, 25, "#98a1ad");
        box(14, 46, 36, 3, ink);
        box(16, 46, 31, 2, "#ebad51");
        for (let x = 18; x < 48; x += 3)
            box(x, 46, 1, 2, "#a96a24");
        for (const cx of [23, 53]) {
            for (let y = -12; y <= 12; y++)
                for (let x = -12; x <= 12; x++) {
                    const r = Math.hypot(x, y);
                    if (r > 12.5)
                        continue;
                    const angle = (((Math.atan2(y, x) + Math.PI * 2 + r * 0.085) * 9) / (2 * Math.PI)) % 1;
                    box(cx + x, 31 + y, 1, 1, r < 2.5
                        ? "#b7c0ca"
                        : r < 4
                            ? ink
                            : r > 11.5
                                ? "#8d97a6"
                                : r > 10.5 || angle < 0.38
                                    ? "#161a21"
                                    : angle < 0.55
                                        ? "#a1a9b3"
                                        : "#525d6d");
                }
        }
        box(36, 19, 4, 2, orange);
        box(36, 41, 4, 2, orange);
        box(67, 21, 2, 5, orange);
    }
}
let data = { now: 0, interval: 5, last: {}, history: {} };
let failure = false, paused = false, filter = "all", selected;
const period = el("period");
const dialog = document.querySelector("dialog");
const fresh = (s) => !!s && data.now - s.at <= data.interval * 2.5 && !failure;
const status = (s) => !s ? "미수신" : !fresh(s) ? "지연" : s.pressure === 4 ? "위험" : s.pressure === 2 ? "주의" : "정상";
function layerLabel([id, , fallback], short = false) {
    // Standalone monitors without launcher logs retain the measured five-device profile.
    if (!data.now || data.route === null)
        return short ? "대기" : "경로 대기";
    const layers = data.route ? data.route.layers[id].join("–") : fallback;
    const output = (data.route?.output ?? "gpu0") === id;
    return layers + (output ? (short ? " +출력" : " + 출력") : "");
}
function curve(id, large = false) {
    const start = data.now - Number(period.value) * 60;
    const values = (data.history[id] || []).filter(([t]) => t >= start);
    if (values.length < 2)
        return '<span class="muted">표본 부족</span>';
    const ys = values.map(([, y]) => y);
    const lo = Math.min(...ys), hi = Math.max(...ys);
    const span = Math.max(32, hi - lo), w = large ? 440 : 140, h = large ? 120 : 34;
    let area = "", line = "", path = "", prev = 0, left = 0, x = 0, y = 0;
    for (const [t, v] of values) {
        if (path && t - prev > Math.max(95, data.interval * 2.5)) {
            line += path;
            area += path + ` L${x} ${h} H${left} Z`;
            path = "";
        }
        x = 2 + Math.round(((t - start) / (data.now - start)) * (w - 4));
        y = Math.round(h / 2 - ((v - (hi + lo) / 2) / span) * (h - 8));
        if (!path)
            left = x;
        path += (path ? "L" : "M") + x + " " + y + " ";
        prev = t;
    }
    line += path;
    area += path + `L${x} ${h} H${left} Z`;
    const gid = "fill" + id + Number(large);
    return `<svg class="curve" role="img" aria-label="최소 ${lo}, 최대 ${hi} MiB" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><defs>
  <linearGradient id="${gid}" x2="0" y2="1"><stop stop-color="currentColor" stop-opacity=".21"/><stop offset="1" stop-color="currentColor" stop-opacity=".015"/></linearGradient></defs>
  <path d="${area}" fill="url(#${gid})"/><path d="${line}" fill="none" stroke="currentColor" stroke-width="${large ? 2 : 1.6}" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
  <circle cx="${x}" cy="${y}" r="2" fill="currentColor"/></svg>`;
}
function details(stage) {
    const [id, name] = stage, s = data.last[id];
    el("detail-title").textContent = name + " · " + hardware(id);
    const samples = (data.history[id] || [])
        .filter(([t]) => data.now - t <= Number(period.value) * 60)
        .map(([, v]) => v);
    const items = [
        ["컴퓨터", gpu(id) ? "Windows PC · WSL2" : name + " · macOS"],
        ["담당 레이어", layerLabel(stage) + (id === "gpu0" ? " · 조정자" : "")],
        ["사용량", s ? fmt(s.used) + " / " + fmt(s.total) + " MiB" : "—"],
        [gpu(id) ? "남은 VRAM" : "회수 가능 추정치", s ? fmt(s.total - s.used) + " MiB" : "—"],
        ...(gpu(id)
            ? [["GPU 연산 사용률", s?.util != null ? s.util + "%" : "—"]]
            : [
                [
                    "메모리 압력",
                    { 1: "정상", 2: "주의", 4: "위험" }[s?.pressure || 0] || "—",
                ],
                ["워커 RSS", s?.rss != null ? fmt(s.rss) + " MiB" : "—"],
                ["시스템 스왑", s?.swap != null ? fmt(s.swap) + " MiB" : "—"],
            ]),
        ["마지막 측정", s ? clock(s.at) + " · " + (paused ? "일시정지" : status(s)) : "미수신"],
    ];
    el("detail").className = backend(id);
    el("detail").innerHTML =
        `<div class="chart-head">최근 ${period.selectedOptions[0].text.replace("최근 ", "")}<span>${samples.length ? fmt(Math.min(...samples)) + " – " + fmt(Math.max(...samples)) + " MiB" : "미수신"}</span></div>
    ${curve(id, true)}<dl>${items.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
    <p>${gpu(id) ? "nvidia-smi의 장치 전체 VRAM입니다. 같은 PC의 두 GPU는 시스템 RAM을 공유합니다." : "통합 메모리에서 여유 페이지와 파일 기반 페이지를 뺀 추정값입니다. RSS는 워커 프로세스의 상주 메모리입니다."}</p>`;
}
function setup() {
    sprite(el("rhino"), "rhino");
    for (const stage of stages) {
        const [id, name] = stage;
        const device = document.createElement("button");
        device.className = "machine";
        device.id = "card" + id;
        device.innerHTML = `<canvas width="76" height="54" aria-hidden="true"></canvas><b><i class="dot"></i>${name}</b><span data-short="대기">경로 대기</span>`;
        el("devices").append(device);
        sprite(device.querySelector("canvas"), backend(id));
        const row = document.createElement("tr");
        row.className = backend(id);
        row.id = "row" + id;
        row.innerHTML = `<th scope="row"><button class="open" aria-label="${name} 상세 정보"><span class="glyph">${gpu(id) ? icon.gpu : icon.mac}</span><span>${name}<small>${hardware(id)}</small></span></button></th>
      <td>${hardware(id)}</td><td class="amt"></td><td class="ratio"></td><td class="trend"></td><td>${icon.arrow}</td>`;
        el("rows").append(row);
        const open = () => {
            selected = stage;
            details(stage);
            dialog.showModal();
        };
        row.onclick = open;
        device.onclick = open;
    }
    el("close").innerHTML = icon.close;
    el("close").onclick = () => dialog.close();
    dialog.onclose = () => {
        selected = undefined;
    };
    dialog.onclick = (e) => {
        const b = dialog.getBoundingClientRect();
        if (e.target === dialog &&
            (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom))
            dialog.close();
    };
}
function render() {
    let count = 0;
    for (const stage of stages) {
        const [id] = stage;
        const s = data.last[id], card = el("card" + id), row = el("row" + id);
        const label = card.querySelector("span");
        const pending = !data.now || data.route === null;
        label.textContent = (pending ? "" : "레이어 ") + layerLabel(stage);
        label.dataset.short = (pending ? "" : "L") + layerLabel(stage, true);
        const ok = fresh(s), warn = ok && (s?.pressure || 0) > 1;
        if (ok)
            count++;
        card.classList.toggle("missing", !ok);
        card.classList.toggle("warn", warn);
        card.title = status(s) + (s ? " · " + clock(s.at) : "");
        row.hidden = filter !== "all" && filter !== backend(id);
        row.classList.toggle("missing", !ok);
        row.cells[2].innerHTML = s
            ? `<strong>${gib(s.used)}</strong> <span>/ ${(s.total / 1024).toFixed(1)} GiB</span>`
            : "—";
        const pct = s ? (s.used / s.total) * 100 : 0;
        row.cells[3].innerHTML = s
            ? `<div class="meter"><div class="bar"><div style="width:${pct}%"></div></div><b>${pct.toFixed(1)}%</b></div>${ok && !warn ? "" : "<em>" + status(s) + " · " + clock(s.at) + "</em>"}`
            : "미수신";
        row.cells[4].innerHTML = curve(id);
        row.cells[4].title = row.cells[4].querySelector("svg")?.getAttribute("aria-label") || "표본 부족";
    }
    const active = stages.filter(([id]) => filter === "all" || filter === backend(id));
    el("summary").innerHTML = icon.chip + `<span>장치 <b>${count}/5</b></span>`;
    el("connection").textContent = paused
        ? "일시정지"
        : failure
            ? "연결 끊김"
            : !data.now
                ? "연결 중"
                : count === 5
                    ? "실시간"
                    : count
                        ? "일부 지연"
                        : "수신 대기";
    document.body.classList.toggle("idle", paused || failure || count !== 5);
    el("interval").textContent = data.interval + "초 간격";
    const job = data.last.prefill;
    const pct = job ? (100 * job.done) / job.size : 0;
    el("job").innerHTML = job
        ? `<div class="job-label">${icon.pulse} ${fresh(job) ? "프리필" : "최근 프리필"} <b>${pct.toFixed(1)}%</b></div>
      <div class="track"><div style="width:${pct}%"></div></div>
      <div class="tokens">${fmt(job.done)} <span>/ ${fmt(job.size)} tokens</span></div>
      <div class="rate">${fresh(job) ? job.rate.toFixed(2) + " tok/s" : clock(job.at)}</div>`
        : '<div class="job-label">' + icon.pulse + " 프리필 정보 없음</div>";
    el("sources").textContent =
        filter === "cuda"
            ? "두 GPU는 동일한 WSL2 호스트에서 실행됩니다."
            : filter === "metal"
                ? "통합 메모리 사용량은 회수 가능한 메모리를 제외한 추정치입니다."
                : "CUDA는 VRAM, Metal은 통합 메모리 추정치입니다.";
    const stamp = Math.max(...active.map(([id]) => data.last[id]?.at || 0));
    el("updated").textContent = stamp ? "마지막 측정 " + clock(stamp) : "";
    if (selected)
        details(selected);
}
let timer = 0, epoch = 0;
async function refresh() {
    const seq = ++epoch;
    const ctl = new AbortController(), abort = window.setTimeout(() => ctl.abort(), 4500);
    try {
        const res = await fetch("/api/metrics", { signal: ctl.signal, cache: "no-store" });
        if (!res.ok)
            throw Error();
        const next = await res.json();
        if (seq !== epoch)
            return;
        data = next;
        failure = false;
    }
    catch {
        if (seq === epoch)
            failure = true;
    }
    finally {
        clearTimeout(abort);
    }
    if (seq !== epoch)
        return;
    render();
    timer = window.setTimeout(refresh, 5000);
}
function theme(dark) {
    document.documentElement.classList.toggle("dark", dark);
    el("theme").innerHTML = dark ? icon.sun : icon.moon;
    el("theme").title = dark ? "밝은 테마" : "어두운 테마";
}
setup();
theme(localStorage.getItem("theme") === "dark");
el("theme").onclick = () => {
    const dark = !document.documentElement.classList.contains("dark");
    theme(dark);
    localStorage.setItem("theme", dark ? "dark" : "light");
};
el("pause").innerHTML = icon.pause;
el("pause").onclick = () => {
    paused = !paused;
    epoch++;
    clearTimeout(timer);
    el("pause").innerHTML = paused ? icon.play : icon.pause;
    el("pause").setAttribute("aria-label", paused ? "새로고침 재개" : "새로고침 일시정지");
    render();
    if (!paused)
        void refresh();
};
for (const btn of document.querySelectorAll("[data-filter]")) {
    btn.onclick = () => {
        filter = btn.dataset.filter;
        for (const b of el("filters").children)
            b.setAttribute("aria-pressed", String(b === btn));
        render();
    };
}
period.onchange = render;
render();
void refresh();
export {};
