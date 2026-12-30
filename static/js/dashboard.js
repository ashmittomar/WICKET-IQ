
"use strict";

// ==========================================
// WICKET-IQ CONFIGURATION
// ==========================================

const API = "";

const $ = (id) => document.getElementById(id);


// ==========================================
// HTML SECURITY HELPER
// ==========================================

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);
}


// ==========================================
// PAGE NAVIGATION
// ==========================================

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

    $("main-nav").classList.remove("open");

    $("menu-toggle").setAttribute("aria-expanded", "false");

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });
}


// Header and brand navigation

document.querySelectorAll("[data-page]").forEach(link => {

    link.addEventListener("click", event => {

        event.preventDefault();

        showPage(link.dataset.page);

    });

});


// Home page buttons

document.querySelectorAll("[data-goto]").forEach(button => {

    button.addEventListener("click", () => {

        showPage(button.dataset.goto);

    });

});


// ==========================================
// MOBILE NAVIGATION
// ==========================================

$("menu-toggle").addEventListener("click", () => {

    const nav = $("main-nav");

    nav.classList.toggle("open");

    $("menu-toggle").setAttribute(
        "aria-expanded",
        nav.classList.contains("open") ? "true" : "false"
    );

});


// ==========================================
// POPULATE SELECT OPTIONS
// ==========================================

function setOptions(select, values, placeholder) {

    if (!select) return;

    // Clear existing options
    select.innerHTML = "";

    // Create blank placeholder
    const first = document.createElement("option");

    first.value = "";
    first.textContent = placeholder;
    first.disabled = true;
    first.selected = true;

    select.appendChild(first);

    // Add available options without selecting any
    (values || []).forEach(value => {

        const option = document.createElement("option");

        option.value = value;
        option.textContent = value;

        select.appendChild(option);

    });

    // Explicitly keep placeholder selected
    select.value = "";

}


// ==========================================
// TOSS WINNER OPTIONS
// ==========================================

function updateTossTeams() {

    const team1 = $("team-1").value;
    const team2 = $("team-2").value;

    const toss = $("toss-winner");

    // Always reset toss winner when either team changes
    toss.innerHTML = "";

    const placeholder = document.createElement("option");

    placeholder.value = "";
    placeholder.textContent = "Select Toss Winner";
    placeholder.disabled = true;
    placeholder.selected = true;

    toss.appendChild(placeholder);

    // Add only the two selected teams
    [team1, team2].filter(Boolean).forEach(team => {

        const option = document.createElement("option");

        option.value = team;
        option.textContent = team;

        toss.appendChild(option);

    });

    // Do not automatically select a toss winner
    toss.value = "";

}


// ==========================================
// LOAD PREDICTION OPTIONS FROM FLASK
// ==========================================

async function loadPredictionOptions() {

    const ids = [
        "team-1",
        "team-2",
        "season",
        "venue",
        "city"
    ];

    try {

        const response = await fetch(
            `${API}/api/prediction/options`
        );

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Could not load prediction options."
            );

        }


        // ==================================
        // POPULATE DROPDOWNS
        // ==================================

        setOptions(
            $("team-1"),
            data.teams,
            "Select Team 1"
        );

        setOptions(
            $("team-2"),
            data.teams,
            "Select Team 2"
        );

        setOptions(
            $("season"),
            data.seasons,
            "Select Season"
        );

        setOptions(
            $("venue"),
            data.venues,
            "Select Venue"
        );

        setOptions(
            $("city"),
            data.cities,
            "Select City"
        );


        // ==================================
        // RESET ALL SELECTIONS
        // ==================================

        $("team-1").value = "";
        $("team-2").value = "";
        $("season").value = "";
        $("venue").value = "";
        $("city").value = "";

        // Toss winner starts empty
        updateTossTeams();

        // Toss decision starts empty
        $("toss-decision").value = "";


        console.log("WICKET-IQ prediction options loaded.");

        console.log("All prediction fields are awaiting user input.");

    } catch (error) {

        console.error(
            "Prediction options error:",
            error
        );

        ids.forEach(id => {

            $(id).innerHTML =
                '<option value="">Options unavailable</option>';

        });

        $("toss-winner").innerHTML =
            '<option value="">Options unavailable</option>';

        showPredictionError(
            `Could not load match options: ${error.message}. Check that the Flask server is running.`
        );

    }

}


// ==========================================
// TEAM CHANGE EVENTS
// ==========================================

// Whenever Team 1 changes, reset toss winner

$("team-1").addEventListener(
    "change",
    updateTossTeams
);


// Whenever Team 2 changes, reset toss winner

$("team-2").addEventListener(
    "change",
    updateTossTeams
);


// ==========================================
// ERROR DISPLAY
// ==========================================

function showPredictionError(message) {

    $("prediction-result").innerHTML = `
        <div class="error-message">
            ${escapeHTML(message)}
        </div>
    `;

}


// ==========================================
// FORMAT PERCENTAGE
// ==========================================

function formatPercent(value) {

    const number = Number(value);

    return Number.isFinite(number)
        ? `${(number * 100).toFixed(1)}%`
        : "—";

}


// ==========================================
// RENDER PREDICTION RESULTS
// ==========================================

function renderPrediction(data) {

    const p1 = Number(
        data.team_1_win_probability
    );

    const p2 = Number(
        data.team_2_win_probability
    );

    const history = data.historical_features || {};

    $("prediction-result").innerHTML = `

        <div class="result-top">

            <div>

                <span class="result-kicker">
                    02 / MODEL OUTPUT ·
                    ${escapeHTML(data.model || "XGBoost")}
                </span>

                <h2 class="result-winner">
                    ${escapeHTML(data.predicted_winner || "Prediction unavailable")}
                </h2>

                <p class="result-subtitle">
                    Predicted winner based on the submitted match configuration
                </p>

            </div>

            <span class="result-chip">
                ${escapeHTML(data.competition || "IPL")} MATCH ESTIMATE
            </span>

        </div>


        <div class="probability-row">

            <article class="probability-card">

                <div class="probability-head">

                    <strong>
                        ${escapeHTML(data.team_1)}
                    </strong>

                    <span class="probability-value">
                        ${p1.toFixed(2)}%
                    </span>

                </div>

                <div class="probability-track">

                    <div
                        class="probability-fill"
                        style="width:${Math.max(0, Math.min(100, p1))}%"
                    ></div>

                </div>

            </article>


            <article class="probability-card secondary">

                <div class="probability-head">

                    <strong>
                        ${escapeHTML(data.team_2)}
                    </strong>

                    <span class="probability-value">
                        ${p2.toFixed(2)}%
                    </span>

                </div>

                <div class="probability-track">

                    <div
                        class="probability-fill"
                        style="width:${Math.max(0, Math.min(100, p2))}%"
                    ></div>

                </div>

            </article>

        </div>


        <div class="result-details">

            <div class="result-detail">

                <span>TEAM 1 HISTORICAL WIN RATE</span>

                <strong>
                    ${formatPercent(history.team_1_historical_win_rate)}
                </strong>

            </div>


            <div class="result-detail">

                <span>TEAM 2 HISTORICAL WIN RATE</span>

                <strong>
                    ${formatPercent(history.team_2_historical_win_rate)}
                </strong>

            </div>


            <div class="result-detail">

                <span>HEAD-TO-HEAD MATCHES</span>

                <strong>
                    ${Number(
                        history.head_to_head_matches ?? 0
                    ).toLocaleString("en-IN")}
                </strong>

            </div>

        </div>


        <p class="result-footnote">

            ${escapeHTML(
                data.note ||
                "Probabilities are model estimates, not guarantees."
            )}

            Historical test accuracy:
            ${Number(
                data.model_accuracy ?? 53.85
            ).toFixed(2)}%.

        </p>

    `;

}


// ==========================================
// SUBMIT MATCH PREDICTION
// ==========================================

$("prediction-form").addEventListener(
    "submit",
    async event => {

        event.preventDefault();


        // ==================================
        // GET USER INPUT
        // ==================================

        const team1 = $("team-1").value;

        const team2 = $("team-2").value;


        // ==================================
        // VALIDATE TEAMS
        // ==================================

        if (!team1 || !team2) {

            return showPredictionError(
                "Please select both teams before generating a prediction."
            );

        }


        if (team1 === team2) {

            return showPredictionError(
                "Team 1 and Team 2 must be different."
            );

        }


        // ==================================
        // PREPARE API PAYLOAD
        // ==================================

        const payload = {

            team_1: team1,

            team_2: team2,

            season: $("season").value,

            venue: $("venue").value,

            city: $("city").value,

            toss_winner: $("toss-winner").value,

            toss_decision: $("toss-decision").value

        };


        // ==================================
        // VALIDATE ALL FIELDS
        // ==================================

        if (
            Object.values(payload).some(
                value => !value
            )
        ) {

            return showPredictionError(
                "Please complete all match details, including toss winner and toss decision."
            );

        }


        // ==================================
        // PREVENT SAME TEAM SELECTION
        // ==================================

        if (
            payload.toss_winner !== team1 &&
            payload.toss_winner !== team2
        ) {

            return showPredictionError(
                "Toss winner must be one of the two selected teams."
            );

        }


        // ==================================
        // START PREDICTION
        // ==================================

        const button = $("predict-button");

        button.disabled = true;

        button.innerHTML = "CALCULATING...";


        $("prediction-result").innerHTML = `

            <div class="result-empty">

                <span class="result-mark">W / I</span>

                <h2>READING THE MATCH.</h2>

                <p>
                    Preparing historical features and running
                    the XGBoost model...
                </p>

            </div>

        `;


        try {

            const response = await fetch(
                `${API}/api/predict/match`,
                {

                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify(payload)

                }
            );


            const data = await response.json();


            if (!response.ok || !data.success) {

                throw new Error(
                    data.error || "Prediction request failed."
                );

            }


            // ==================================
            // DISPLAY PREDICTION
            // ==================================

            renderPrediction(data);


        } catch (error) {

            console.error(
                "Prediction error:",
                error
            );

            showPredictionError(
                `${error.message} Please verify the selected teams, season, venue and city, then try again.`
            );


        } finally {

            button.disabled = false;

            button.innerHTML =
                'GENERATE PREDICTION <span>↗</span>';

        }

    }
);


// ==========================================
// INITIALIZE APPLICATION
// ==========================================

document.addEventListener(
    "DOMContentLoaded",
    () => {

        loadPredictionOptions();

    }
);
