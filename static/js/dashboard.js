
"use strict";

// ============================================================
// WICKET-IQ — PUBLIC PREDICTION FRONTEND
// ============================================================

const API = "";

const $ = id => document.getElementById(id);

const COMPETITIONS = ["IPL", "T20I", "BBL", "WPL"];

const TASK_INFO = {
    match_winner: {
        title: "MATCH WINNER PREDICTION",
        description: "Estimate the winning probability of the selected teams."
    },
    innings_score: {
        title: "INNINGS SCORE PREDICTION",
        description: "Estimate the final score using the current innings situation."
    },
    batter: {
        title: "BATTER PERFORMANCE",
        description: "Estimate a batter's runs using available historical statistics."
    },
    bowler: {
        title: "BOWLER PERFORMANCE",
        description: "Estimate a bowler's wickets using available historical statistics."
    }
};

const optionsCache = {};

let activeCompetition = "IPL";

const activeTasks = {
    ipl: "match_winner",
    t20i: "match_winner",
    bbl: "match_winner",
    wpl: "match_winner"
};


// ============================================================
// SAFE TEXT HANDLING
// ============================================================

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[character]);
}


// ============================================================
// API HELPERS
// ============================================================

async function apiGet(url) {
    const response = await fetch(`${API}${url}`, {
        method: "GET",
        headers: {
            "Accept": "application/json"
        },
        credentials: "same-origin",
        cache: "no-store"
    });

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("The server returned an invalid response.");
    }

    if (!response.ok) {
        throw new Error(data.error || "Unable to retrieve information.");
    }

    return data;
}


async function apiPost(url, payload) {
    const response = await fetch(`${API}${url}`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            "Accept": "application/json"
        },
        credentials: "same-origin",
        cache: "no-store",
        body: JSON.stringify(payload)
    });

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("The server returned an invalid response.");
    }

    if (!response.ok || !data.success) {
        throw new Error(data.error || "Prediction request failed.");
    }

    return data;
}


// ============================================================
// OPTIONS
// ============================================================

async function loadCompetitionOptions(competition) {
    if (optionsCache[competition]) {
        return optionsCache[competition];
    }

    const data = await apiGet(
        `/api/prediction/options?competition=${encodeURIComponent(competition)}`
    );

    optionsCache[competition] = data;
    return data;
}


// ============================================================
// DOM ELEMENT HELPERS
// ============================================================

function createElement(tag, className, text) {
    const element = document.createElement(tag);

    if (className) {
        element.className = className;
    }

    if (text !== undefined) {
        element.textContent = text;
    }

    return element;
}


function createSelect(name, labelText, values, placeholder) {
    const wrapper = createElement("div", "field-group");

    const label = createElement("label", "", labelText);
    label.htmlFor = `field-${name}`;

    const select = createElement("select", "dark-select");
    select.id = `field-${name}`;
    select.name = name;
    select.required = true;

    const first = document.createElement("option");
    first.value = "";
    first.textContent = placeholder || `Select ${labelText}`;
    first.disabled = true;
    first.selected = true;
    select.appendChild(first);

    (values || []).forEach(value => {
        const option = document.createElement("option");
        option.value = String(value);
        option.textContent = String(value);
        select.appendChild(option);
    });

    wrapper.append(label, select);
    return wrapper;
}


function createInput(
    name,
    labelText,
    options = {}
) {
    const wrapper = createElement("div", "field-group");

    const label = createElement("label", "", labelText);
    label.htmlFor = `field-${name}`;

    const input = createElement("input", "dark-input");
    input.id = `field-${name}`;
    input.name = name;
    input.type = options.type || "number";
    input.required = options.required !== false;

    if (options.min !== undefined) {
        input.min = String(options.min);
    }

    if (options.max !== undefined) {
        input.max = String(options.max);
    }

    if (options.step !== undefined) {
        input.step = String(options.step);
    } else {
        input.step = "1";
    }

    if (options.placeholder) {
        input.placeholder = options.placeholder;
    }

    wrapper.append(label, input);
    return wrapper;
}


function appendFields(grid, definitions, options) {
    definitions.forEach(definition => {
        if (definition.type === "select") {
            grid.appendChild(
                createSelect(
                    definition.name,
                    definition.label,
                    options[definition.options] || [],
                    definition.placeholder
                )
            );
        } else {
            grid.appendChild(
                createInput(
                    definition.name,
                    definition.label,
                    definition
                )
            );
        }
    });
}


// ============================================================
// FORM DEFINITIONS
// ============================================================

function getFormDefinitions(task, options) {
    if (task === "match_winner") {
        return [
            {
                type: "select",
                name: "team_1",
                label: "Team 1",
                options: "teams"
            },
            {
                type: "select",
                name: "team_2",
                label: "Team 2",
                options: "teams"
            },
            {
                type: "select",
                name: "toss_winner",
                label: "Toss Winner",
                options: "teams"
            },
            {
                type: "select",
                name: "toss_decision",
                label: "Toss Decision",
                options: "toss_decisions"
            },
            {
                type: "select",
                name: "season",
                label: "Season",
                options: "seasons"
            },
            {
                type: "select",
                name: "venue",
                label: "Venue",
                options: "venues"
            },
            {
                type: "select",
                name: "city",
                label: "City",
                options: "cities"
            }
        ];
    }

    if (task === "innings_score") {
        return [
            {
                type: "select",
                name: "season",
                label: "Season",
                options: "seasons"
            },
            {
                type: "select",
                name: "venue",
                label: "Venue",
                options: "venues"
            },
            {
                type: "select",
                name: "city",
                label: "City",
                options: "cities"
            },
            {
                type: "select",
                name: "batting_team",
                label: "Batting Team",
                options: "teams"
            },
            {
                type: "select",
                name: "innings",
                label: "Innings",
                options: "innings"
            },
            {
                name: "overs_completed",
                label: "Completed Overs",
                min: 0,
                max: 20,
                placeholder: "Example: 10"
            },
            {
                name: "balls_in_over",
                label: "Legal Balls in Current Over",
                min: 0,
                max: 5,
                placeholder: "Example: 3"
            },
            {
                name: "runs_so_far",
                label: "Current Total Runs",
                min: 0,
                max: 400
            },
            {
                name: "wickets_so_far",
                label: "Wickets Fallen",
                min: 0,
                max: 10
            },
            {
                name: "batter_runs_so_far",
                label: "Runs Scored by Batters",
                min: 0,
                max: 400
            },
            {
                name: "extras_so_far",
                label: "Total Extras",
                min: 0,
                max: 400
            },
            {
                name: "fours_so_far",
                label: "Number of Fours",
                min: 0,
                max: 40
            },
            {
                name: "sixes_so_far",
                label: "Number of Sixes",
                min: 0,
                max: 30
            },
            {
                name: "wides_so_far",
                label: "Wides",
                min: 0,
                max: 50
            },
            {
                name: "no_balls_so_far",
                label: "No-Balls",
                min: 0,
                max: 30
            }
        ];
    }

    if (task === "batter") {
        return [
            {
                type: "select",
                name: "batter",
                label: "Batter",
                options: "batters"
            },
            {
                type: "select",
                name: "batting_team",
                label: "Batting Team",
                options: "teams"
            },
            {
                type: "select",
                name: "opponent",
                label: "Opponent",
                options: "teams"
            },
            {
                type: "select",
                name: "season",
                label: "Season",
                options: "seasons"
            },
            {
                type: "select",
                name: "venue",
                label: "Venue",
                options: "venues"
            },
            {
                type: "select",
                name: "city",
                label: "City",
                options: "cities"
            },
            {
                type: "select",
                name: "innings",
                label: "Innings",
                options: "innings"
            }
        ];
    }

    if (task === "bowler") {
        return [
            {
                type: "select",
                name: "bowler",
                label: "Bowler",
                options: "bowlers"
            },
            {
                type: "select",
                name: "batting_team",
                label: "Bowling Team",
                options: "teams"
            },
            {
                type: "select",
                name: "opponent",
                label: "Opponent",
                options: "teams"
            },
            {
                type: "select",
                name: "season",
                label: "Season",
                options: "seasons"
            },
            {
                type: "select",
                name: "venue",
                label: "Venue",
                options: "venues"
            },
            {
                type: "select",
                name: "city",
                label: "City",
                options: "cities"
            },
            {
                type: "select",
                name: "innings",
                label: "Innings",
                options: "innings"
            }
        ];
    }

    return [];
}


// ============================================================
// PAGE NAVIGATION
// ============================================================

function showPage(pageId) {
    const target = $(pageId);

    if (!target) return;

    document.querySelectorAll(".page").forEach(page => {
        page.classList.remove("active");
    });

    target.classList.add("active");

    document.querySelectorAll(".nav-link").forEach(link => {
        link.classList.toggle(
            "active",
            link.dataset.page === pageId
        );
    });

    const nav = $("main-nav");
    const menu = $("menu-toggle");

    if (nav) nav.classList.remove("open");

    if (menu) {
        menu.setAttribute("aria-expanded", "false");
    }

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });

    const competition = pageId.toUpperCase();

    if (COMPETITIONS.includes(competition)) {
        openCompetition(competition);
    }
}


document.querySelectorAll("[data-page]").forEach(link => {
    link.addEventListener("click", event => {
        event.preventDefault();
        showPage(link.dataset.page);
    });
});


document.querySelectorAll("[data-goto]").forEach(button => {
    button.addEventListener("click", () => {
        showPage(button.dataset.goto);
    });
});


// ============================================================
// MOBILE NAVIGATION
// ============================================================

const menuToggle = $("menu-toggle");

if (menuToggle) {
    menuToggle.addEventListener("click", () => {
        const nav = $("main-nav");

        if (!nav) return;

        nav.classList.toggle("open");

        menuToggle.setAttribute(
            "aria-expanded",
            nav.classList.contains("open") ? "true" : "false"
        );
    });
}


// ============================================================
// COMPETITION AND TASK NAVIGATION
// ============================================================

async function openCompetition(competition) {
    activeCompetition = competition;

    const pageId = competition.toLowerCase();
    const task = activeTasks[pageId] || "match_winner";

    updateTaskTabs(pageId, task);
    await renderTaskForm(competition, task);
}


document.querySelectorAll(".competition-page").forEach(page => {
    const competition = page.dataset.competition;
    const pageId = competition.toLowerCase();

    page.querySelectorAll(".task-tab").forEach(tab => {
        tab.addEventListener("click", async () => {
            const task = tab.dataset.task;

            if (!TASK_INFO[task]) return;

            activeTasks[pageId] = task;
            updateTaskTabs(pageId, task);
            await renderTaskForm(competition, task);
        });
    });
});


function updateTaskTabs(pageId, task) {
    const page = $(pageId);

    if (!page) return;

    page.querySelectorAll(".task-tab").forEach(tab => {
        const active = tab.dataset.task === task;

        tab.classList.toggle("active", active);
        tab.setAttribute("aria-selected", active ? "true" : "false");
    });
}


// ============================================================
// FORM RENDERING
// ============================================================

async function renderTaskForm(competition, task) {
    const panel = $(`${competition.toLowerCase()}-task-panel`);

    if (!panel) return;

    const info = TASK_INFO[task];

    if (!info) return;

    panel.replaceChildren(
        createElement(
            "div",
            "task-loading",
            `LOADING ${competition} ${task.replaceAll("_", " ").toUpperCase()}...`
        )
    );

    try {
        const options = await loadCompetitionOptions(competition);

        // Ignore a late response if the user has switched to another task.
        if (
            activeCompetition !== competition ||
            activeTasks[competition.toLowerCase()] !== task
        ) {
            return;
        }

        panel.replaceChildren();

        const heading = createElement("div", "task-heading");
        const headingContent = document.createElement("div");

        headingContent.appendChild(
            createElement("span", "eyebrow", "01 / PREDICTION CONFIGURATION")
        );

        headingContent.appendChild(
            createElement("h2", "", info.title)
        );

        headingContent.appendChild(
            createElement("p", "", info.description)
        );

        heading.appendChild(headingContent);
        heading.appendChild(
            createElement("span", "model-pill", `${competition} · XGBOOST`)
        );

        panel.appendChild(heading);

        const form = createElement("form", "task-form");
        form.dataset.competition = competition;
        form.dataset.task = task;

        const grid = createElement("div", "dynamic-form-grid");

        appendFields(
            grid,
            getFormDefinitions(task, options),
            options
        );

        form.appendChild(grid);

        const footer = createElement("div", "task-form-foot");
        const helper = createElement(
            "p",
            "",
            "Inputs are validated by the prediction service before model execution."
        );

        const statusDot = createElement("span", "status-dot");
        helper.prepend(statusDot);

        const submit = createElement("button", "button-primary");
        submit.type = "submit";
        submit.textContent = "GENERATE PREDICTION ↗";

        footer.append(helper, submit);
        form.appendChild(footer);

        panel.appendChild(form);

        const notice = createElement("div", "task-notice");

        if (task === "batter" || task === "bowler") {
            notice.textContent =
                "Historical player features are retrieved by the server from the latest available pre-match record. They are not entered manually.";
        } else if (task === "match_winner") {
            notice.textContent =
                "Match type is automatically set to T20. Select the teams, toss information and match location.";
        } else {
            notice.textContent =
                "Enter the current innings totals and delivery details carefully. Batter runs plus extras must equal the current total.";
        }

        panel.appendChild(notice);

        const result = createElement("div", "task-result");
        result.id = `${competition.toLowerCase()}-result`;

        result.appendChild(
            createElement("span", "result-kicker", "02 / MODEL OUTPUT")
        );

        result.appendChild(
            createElement("h2", "result-title", "READY WHEN YOU ARE.")
        );

        result.appendChild(
            createElement(
                "p",
                "result-subtitle",
                "Complete the form to generate a model prediction."
            )
        );

        panel.appendChild(result);

        form.addEventListener("submit", handlePredictionSubmit);

    } catch (error) {
        panel.replaceChildren(
            createElement("div", "error-message", error.message)
        );
    }
}


// ============================================================
// INPUT VALIDATION
// ============================================================

function readFormValues(form) {
    const values = {};
    const formData = new FormData(form);

    for (const [key, rawValue] of formData.entries()) {
        const value = String(rawValue).trim();

        if (!value) {
            throw new Error(`Please complete ${key.replaceAll("_", " ")}.`);
        }

        const input = form.elements.namedItem(key);

        if (input && input.type === "number") {
            const number = Number(value);

            if (!Number.isFinite(number)) {
                throw new Error(`${key.replaceAll("_", " ")} must be numeric.`);
            }

            if (input.min !== "" && number < Number(input.min)) {
                throw new Error(`${key.replaceAll("_", " ")} is below the allowed range.`);
            }

            if (input.max !== "" && number > Number(input.max)) {
                throw new Error(`${key.replaceAll("_", " ")} is above the allowed range.`);
            }

            if (input.step === "1" && !Number.isInteger(number)) {
                throw new Error(`${key.replaceAll("_", " ")} must be a whole number.`);
            }

            values[key] = number;
        } else {
            values[key] = value;
        }
    }

    return values;
}


function validateFormValues(task, values) {
    if (
        values.team_1 &&
        values.team_2 &&
        values.team_1 === values.team_2
    ) {
        throw new Error("Team 1 and Team 2 must be different.");
    }

    if (
        values.toss_winner &&
        values.team_1 &&
        values.team_2 &&
        ![values.team_1, values.team_2].includes(values.toss_winner)
    ) {
        throw new Error("Toss winner must be one of the selected teams.");
    }

    if (
        (task === "batter" || task === "bowler") &&
        values.batting_team === values.opponent
    ) {
        throw new Error("Team and opponent must be different.");
    }

    if (task === "innings_score") {
        if (values.overs_completed === 20 && values.balls_in_over > 0) {
            throw new Error("An innings cannot exceed 20 overs.");
        }

        if (
            values.batter_runs_so_far + values.extras_so_far !==
            values.runs_so_far
        ) {
            throw new Error("Batter runs plus extras must equal the current score.");
        }

        if (
            values.fours_so_far * 4 + values.sixes_so_far * 6 >
            values.batter_runs_so_far
        ) {
            throw new Error("Boundary runs cannot exceed batter runs.");
        }
    }
}


// ============================================================
// PREDICTION SUBMISSION
// ============================================================

async function handlePredictionSubmit(event) {
    event.preventDefault();

    const form = event.currentTarget;
    const competition = form.dataset.competition;
    const task = form.dataset.task;

    const button = form.querySelector('button[type="submit"]');
    const result = $(`${competition.toLowerCase()}-result`);

    if (!button || !result) return;

    let values;

    try {
        values = readFormValues(form);
        validateFormValues(task, values);
    } catch (error) {
        showResultError(result, error.message);
        return;
    }

    button.disabled = true;
    button.textContent = "CALCULATING...";

    result.replaceChildren(
        createElement("span", "result-kicker", "02 / MODEL OUTPUT"),
        createElement("h2", "result-title", "PROCESSING THE DATA."),
        createElement(
            "p",
            "result-subtitle",
            `Running the ${competition} prediction model...`
        )
    );

    try {
        const endpoint =
            `/api/predict/${competition.toLowerCase()}/${task}`;

        const data = await apiPost(endpoint, values);

        renderTaskResult(result, data, task);

    } catch (error) {
        showResultError(result, error.message);

    } finally {
        button.disabled = false;
        button.textContent = "GENERATE PREDICTION ↗";
    }
}


// ============================================================
// RESULT HELPERS
// ============================================================

function showResultError(container, message) {
    container.replaceChildren(
        createElement("div", "error-message", message)
    );
}


function renderTaskResult(container, data, task) {
    if (task === "match_winner") {
        renderWinnerResult(container, data);
        return;
    }

    const value = Number(data.prediction);

    const labels = {
        innings_score: {
            title: "ESTIMATED FINAL SCORE",
            unit: "runs"
        },
        batter: {
            title: "ESTIMATED BATTER RUNS",
            unit: "runs"
        },
        bowler: {
            title: "ESTIMATED BOWLER WICKETS",
            unit: "wickets"
        }
    };

    const details = labels[task] || {
        title: "PREDICTED VALUE",
        unit: ""
    };

    container.replaceChildren();

    container.appendChild(
        createElement(
            "span",
            "result-kicker",
            `02 / ${data.competition} MODEL OUTPUT`
        )
    );

    container.appendChild(
        createElement("h2", "result-title", details.title)
    );

    const values = createElement("div", "result-values");
    const valueCard = createElement("div", "result-value");

    valueCard.appendChild(
        createElement("span", "", details.title)
    );

    valueCard.appendChild(
        createElement(
            "strong",
            "",
            Number.isFinite(value) ? value.toFixed(2) : "—"
        )
    );

    const unitCard = createElement("div", "result-value");

    unitCard.appendChild(createElement("span", "", "UNIT"));
    unitCard.appendChild(createElement("strong", "", details.unit));

    values.append(valueCard, unitCard);
    container.appendChild(values);

    container.appendChild(
        createElement(
            "p",
            "result-footnote",
            data.note || "This is a model estimate, not a guaranteed outcome."
        )
    );
}


// ============================================================
// WINNER RESULT
// ============================================================

function renderWinnerResult(container, data) {
    const p1 = Number(data.team_1_win_probability);
    const p2 = Number(data.team_2_win_probability);

    container.replaceChildren();

    container.appendChild(
        createElement(
            "span",
            "result-kicker",
            `02 / ${data.competition} MODEL OUTPUT`
        )
    );

    container.appendChild(
        createElement("h2", "result-title", data.predicted_winner)
    );

    container.appendChild(
        createElement(
            "p",
            "result-subtitle",
            "Model-estimated match winner"
        )
    );

    const row = createElement("div", "probability-row");

    function createProbabilityCard(team, probability, secondary) {
        const card = createElement(
            "article",
            secondary ? "probability-card secondary" : "probability-card"
        );

        const head = createElement("div", "probability-head");
        head.appendChild(createElement("strong", "", team));

        head.appendChild(
            createElement(
                "span",
                "probability-value",
                `${probability.toFixed(2)}%`
            )
        );

        const track = createElement("div", "probability-track");
        const fill = createElement("div", "probability-fill");

        fill.style.width = `${Math.max(0, Math.min(100, probability))}%`;

        track.appendChild(fill);
        card.append(head, track);

        return card;
    }

    row.append(
        createProbabilityCard(data.team_1, p1, false),
        createProbabilityCard(data.team_2, p2, true)
    );

    container.appendChild(row);

    container.appendChild(
        createElement(
            "p",
            "result-footnote",
            data.note || "Probabilities are estimates, not guarantees."
        )
    );
}


// ============================================================
// SYSTEM STATUS
// ============================================================

async function loadSystemStatus() {
    const statusElement = $("system-status");

    if (!statusElement) return;

    try {
        const data = await apiGet("/api/health");

        statusElement.textContent =
            data.status === "running"
                ? `${data.total_models}/16 MODELS`
                : `SYSTEM DEGRADED · ${data.total_models}/16`;

    } catch (error) {
        statusElement.textContent = "SYSTEM OFFLINE";
        console.error("System status error:", error);
    }
}


// ============================================================
// INITIALIZATION
// ============================================================

document.addEventListener("DOMContentLoaded", async () => {
    await loadSystemStatus();

    console.info("WICKET-IQ public prediction frontend initialized.");
});
