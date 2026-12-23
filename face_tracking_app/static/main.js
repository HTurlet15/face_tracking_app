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

async function refreshStatus() {
    try {
        const status = await call("/status");
        document.getElementById("pause-checkbox").checked = status.paused;
        if (status.paused) {
            show("status-line", "Paused");
        } else if (status.is_face_in_view) {
            show("status-line", "Following a face");
        } else {
            show("status-line", "Looking for a face");
        }
        const details = document.getElementById("status-details");
        details.innerHTML = "";
        const rows = [
            ["Distance", status.distance_m === null ? "–" : `${status.distance_m} m`],
            ["Images per second", status.images_per_s],
        ];
        for (const [name, value] of rows) {
            const dt = document.createElement("dt");
            dt.textContent = name;
            const dd = document.createElement("dd");
            dd.textContent = value;
            details.append(dt, dd);
        }
    } catch (error) {
        show("status-line", "Waiting for the app…");
    }
}

let limits = {};
let help = {};

function fillSettings(settings) {
    const form = document.getElementById("settings-form");
    form.innerHTML = "";
    for (const [name, value] of Object.entries(settings)) {
        const row = document.createElement("div");
        row.className = "setting";
        const label = document.createElement("label");
        label.textContent = name;
        const input = document.createElement("input");
        input.type = "number";
        input.step = "any";
        input.name = name;
        input.value = value;
        if (limits[name]) {
            [input.min, input.max] = limits[name];
            input.title = `Between ${limits[name][0]} and ${limits[name][1]}`;
        }
        label.append(input);
        row.append(label);
        if (help[name]) {
            const hint = document.createElement("p");
            hint.className = "hint";
            hint.textContent = help[name];
            row.append(hint);
        }
        form.append(row);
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

document.getElementById("pause-checkbox").addEventListener("change", async (event) => {
    try {
        await call("/pause", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ paused: event.target.checked }),
        });
    } catch (error) {
        show("status-line", "Could not change the pause");
    }
});
document.getElementById("save-btn").addEventListener("click", saveSettings);
document.getElementById("reset-btn").addEventListener("click", resetSettings);

loadSettings();
refreshStatus();
setInterval(refreshStatus, 500);
