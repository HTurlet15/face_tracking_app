// The app's page: what the tracker sees, a pause switch, and the tuning.
// The web server starts before the app's routes exist, so every call retries.

async function call(path, options = {}) {
    const response = await fetch(path, options);
    if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || response.statusText);
    }
    return response.json();
}

function show(id, text) {
    document.getElementById(id).textContent = text;
}

// --- Tabs -------------------------------------------------------------------------------------

const tabs = [...document.querySelectorAll('[role="tab"]')];

function selectTab(tab) {
    for (const other of tabs) {
        const selected = other === tab;
        other.setAttribute("aria-selected", String(selected));
        other.tabIndex = selected ? 0 : -1;
        document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
    }
}

tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (!step) return;
        const next = tabs[(index + step + tabs.length) % tabs.length];
        selectTab(next);
        next.focus();
    });
});

// --- Live -------------------------------------------------------------------------------------

// The view from above: 50 SVG units a metre, the robot at (0, 100), its front up.
const UNITS_PER_M = 50;
const MAX_SHOWN_M = 2;

function setState(kind, text) {
    const line = document.getElementById("status-line");
    line.className = `state state-${kind}`;
    line.textContent = text;
}

function showFace(faceWorldM, inView) {
    const mark = document.getElementById("face-mark");
    if (!faceWorldM) {
        mark.setAttribute("visibility", "hidden");
        return;
    }
    // World frame: x ahead, y to the robot's left. On screen: ahead is up, left is left.
    let [xM, yM] = faceWorldM;
    const distanceM = Math.hypot(xM, yM);
    if (distanceM > MAX_SHOWN_M) {
        xM *= MAX_SHOWN_M / distanceM;
        yM *= MAX_SHOWN_M / distanceM;
    }
    const cx = -yM * UNITS_PER_M;
    const cy = 100 - xM * UNITS_PER_M;
    for (const [id, attributes] of [
        ["face-dot", { cx, cy }],
        ["face-line", { x2: cx, y2: cy }],
    ]) {
        for (const [name, value] of Object.entries(attributes)) {
            document.getElementById(id).setAttribute(name, value.toFixed(1));
        }
    }
    mark.setAttribute("visibility", "visible");
    // A face no longer in view stays where it was last seen, faded.
    mark.classList.toggle("is-old", !inView);
}

async function refreshStatus() {
    try {
        const status = await call("/status");
        document.getElementById("pause-checkbox").checked = status.paused;
        if (status.paused) {
            setState("paused", "Paused");
        } else if (status.is_face_in_view) {
            setState("following", "Following a face");
        } else {
            setState("looking", "Looking for a face");
        }
        showFace(status.face_world_m, status.is_face_in_view && !status.paused);
        const face = status.face_world_m;
        show("fact-distance", status.distance_m === null ? "–" : `${status.distance_m} m`);
        if (face) {
            const yawDeg = Math.round((Math.atan2(face[1], face[0]) * 180) / Math.PI);
            const side = yawDeg > 0 ? "left" : yawDeg < 0 ? "right" : "ahead";
            show("fact-direction", yawDeg === 0 ? "Ahead" : `${Math.abs(yawDeg)}° ${side}`);
        } else {
            show("fact-direction", "–");
        }
        show("fact-rate", status.images_per_s);
    } catch (error) {
        setState("waiting", "Waiting for the app…");
    }
}

document.getElementById("pause-checkbox").addEventListener("change", async (event) => {
    try {
        await call("/pause", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ paused: event.target.checked }),
        });
    } catch (error) {
        setState("waiting", "Could not change the pause");
    }
});

// --- Live camera ------------------------------------------------------------------------------

const cameraCheckbox = document.getElementById("camera-checkbox");
let cameraOn = false;

function svgElement(name, attributes, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text) element.textContent = text;
    return element;
}

function drawCamera(latest) {
    document.getElementById("camera-image").src = `data:image/png;base64,${latest.png}`;
    const overlay = document.getElementById("camera-overlay");
    overlay.setAttribute("viewBox", `0 0 ${latest.width} ${latest.height}`);
    overlay.replaceChildren();
    const [left, top, width, height] = latest.roi;
    const isWhole = width >= latest.width && height >= latest.height;
    if (!isWhole) {
        overlay.append(svgElement("rect", { class: "roi", x: left, y: top, width, height, rx: 2 }));
    }
    for (const face of latest.faces) {
        const [x, y, w, h] = face.box;
        overlay.append(svgElement("rect", { class: "face", x, y, width: w, height: h }));
        overlay.append(svgElement("text", { x, y: Math.max(9, y - 3) }, face.score.toFixed(2)));
    }
}

async function watchCamera() {
    while (cameraOn) {
        const started = performance.now();
        try {
            drawCamera(await call("/camera/latest"));
            show("camera-status", "");
        } catch (error) {
            show("camera-status", "Waiting for an image…");
        }
        // About 5 images a second, at most.
        await new Promise((resolve) => setTimeout(resolve, Math.max(0, 200 - (performance.now() - started))));
    }
}

async function switchCamera(on) {
    cameraOn = on;
    document.getElementById("camera-view").hidden = !on;
    try {
        await call("/camera", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ on }),
        });
    } catch (error) {
        show("camera-status", "Could not switch the camera");
    }
    if (on) watchCamera();
    else show("camera-status", "");
}

cameraCheckbox.addEventListener("change", (event) => switchCamera(event.target.checked));
// Leaving the page turns the camera off; the app also stops by itself once nobody asks.
window.addEventListener("pagehide", () => {
    if (cameraOn) navigator.sendBeacon?.("/camera", new Blob(['{"on": false}'], { type: "application/json" }));
});

// --- Tuning -----------------------------------------------------------------------------------

// The article's chapters, and the settings of each, in settings.py's order.
const CHAPTERS = [
    ["1", "Detect", ["small_image_width_px", "min_face_score", "search_period_s"]],
    ["2", "Place", ["image_age_s", "max_face_distance_m"]],
    ["3", "Search", ["tracking_period_s", "square_face_widths", "min_square_px", "square_target_width_px"]],
    ["4", "Associate", ["enter_score", "stay_score", "same_face_within_deg", "face_present_after_s", "face_lost_after_s"]],
    ["5", "Predict and correct", ["alpha", "beta", "max_jump_m"]],
    ["6", "Move", [
        "turn_duration_s", "look_below_face_deg", "min_move_to_follow_deg", "follow_turn_duration_s",
        "coast_after_s", "coast_s", "coast_max_deg", "body_follows_beyond_deg", "body_slower_than_head",
    ]],
];

let limits = {};
let help = {};
let applied = {};

function settingRow(name, value) {
    const row = document.createElement("div");
    row.className = "setting";
    const label = document.createElement("label");
    label.textContent = name;
    label.htmlFor = `setting-${name}`;
    const input = document.createElement("input");
    input.id = `setting-${name}`;
    input.type = "number";
    input.step = "any";
    input.name = name;
    input.value = value;
    if (limits[name]) {
        [input.min, input.max] = limits[name];
        input.title = `Between ${limits[name][0]} and ${limits[name][1]}`;
    }
    input.addEventListener("input", () => {
        input.classList.toggle("changed", Number(input.value) !== applied[name]);
    });
    row.append(label, input);
    if (help[name]) {
        const hint = document.createElement("p");
        hint.className = "setting-help";
        hint.textContent = help[name];
        row.append(hint);
    }
    return row;
}

function fillSettings(settings) {
    applied = settings;
    const form = document.getElementById("settings-form");
    const opened = new Set([...form.querySelectorAll("details[open]")].map((d) => d.dataset.chapter));
    form.innerHTML = "";
    const groups = CHAPTERS.map(([number, title, names]) => [number, title, names.filter((n) => n in settings)]);
    // A setting the list above doesn't know still shows, at the end.
    const others = Object.keys(settings).filter((n) => !CHAPTERS.some(([, , names]) => names.includes(n)));
    if (others.length) groups.push(["·", "Other", others]);
    for (const [number, title, names] of groups) {
        if (!names.length) continue;
        const details = document.createElement("details");
        details.className = "chapter";
        details.dataset.chapter = number;
        details.open = opened.size ? opened.has(number) : number === "1";
        const summary = document.createElement("summary");
        summary.innerHTML = `<span class="chapter-number">${number}</span>${title}`;
        const count = document.createElement("span");
        count.className = "chapter-count";
        count.textContent = `${names.length} value${names.length > 1 ? "s" : ""}`;
        summary.append(count);
        details.append(summary);
        for (const name of names) {
            details.append(settingRow(name, settings[name]));
        }
        form.append(details);
    }
}

async function loadSettings() {
    try {
        limits = await call("/settings/limits");
        help = await call("/settings/help");
        fillSettings(await call("/settings"));
    } catch (error) {
        setTimeout(loadSettings, 1000);
    }
}

async function saveSettings() {
    const changes = {};
    for (const input of document.querySelectorAll("#settings-form input")) {
        changes[input.name] = Number(input.value);
    }
    try {
        fillSettings(await call("/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(changes),
        }));
        show("settings-message", "Applied.");
    } catch (error) {
        show("settings-message", `Not applied: ${error.message}`);
    }
}

async function resetSettings() {
    try {
        fillSettings(await call("/settings/reset", { method: "POST" }));
        show("settings-message", "Back to defaults.");
    } catch (error) {
        show("settings-message", `Not reset: ${error.message}`);
    }
}

document.getElementById("save-btn").addEventListener("click", saveSettings);
document.getElementById("reset-btn").addEventListener("click", resetSettings);

loadSettings();
refreshStatus();
setInterval(refreshStatus, 500);
