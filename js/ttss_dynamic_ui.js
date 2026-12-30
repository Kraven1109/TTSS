import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * ComfyUI-TTSS Unified Dynamic Adaptive UI & Engine Catalog Extension.
 *
 * Features:
 * - Fetches live /ttss/catalog metadata (status, local models, dynamic voices, language filters).
 * - Dynamically filters model, language, and voice/preset dropdowns when engine changes
 *   (and filters Edge-TTS voices when language filter changes).
 * - Hides irrelevant widgets cleanly across ComfyUI v1.x (widget.hidden) & legacy LiteGraph.
 * - Preserves saved values during workflow load (onConfigure) and never shrinks user node width.
 * - Displays a live Engine Readiness Badge with diagnostic tooltip.
 */

const origProps = new WeakMap();
let cachedCatalog = null;
let catalogPromise = null;

async function fetchCatalog(force = false) {
    if (cachedCatalog && !force) return cachedCatalog;
    if (catalogPromise && !force) return catalogPromise;

    catalogPromise = (async () => {
        try {
            const resp = await api.fetchApi("/ttss/catalog");
            if (resp.ok) {
                cachedCatalog = await resp.json();
                return cachedCatalog;
            }
        } catch (err) {
            console.warn("[TTSS DynamicUI] Could not fetch /ttss/catalog:", err);
        } finally {
            catalogPromise = null;
        }
        return cachedCatalog;
    })();

    return catalogPromise;
}

function toggleWidget(widget, show, node = null) {
    if (!widget) return;
    if (!origProps.has(widget)) {
        origProps.set(widget, {
            origType: widget.type,
            origComputeSize: widget.computeSize,
        });
    }
    const saved = origProps.get(widget);
    const origType = saved.origType || "combo";
    const origComputeSize = saved.origComputeSize || (() => [220, 26]);
    const pairedInput = Array.isArray(node?.inputs)
        ? node.inputs.find((inp) => inp && (inp.name === widget.name || inp.widget?.name === widget.name))
        : null;

    if (show) {
        // Restore type BEFORE hidden: ComfyUI v1.x set type() syncs _visibility from _rawOptions.hidden,
        // and set hidden(false) skips updating _rawOptions.hidden while type is still a legacy hidden type.
        widget.type = origType;
        widget.hidden = false;
        widget.computeSize = origComputeSize;
        if (pairedInput && Array.isArray(pairedInput.pos) && pairedInput.pos[0] < -10000) {
            delete pairedInput.pos;
        }
    } else {
        widget.hidden = true;
        widget.type = "ttssHidden";
        widget.computeSize = () => [0, -4];
        widget.y = undefined;
        widget.last_y = undefined;
        // Move unlinked hidden widget input slots off-canvas so LiteGraph hit-testing
        // cannot hijack clicks/wires onto hidden widgets.
        if (pairedInput && pairedInput.link == null) {
            pairedInput.pos = [-99999, -99999];
        }
    }

    // DOM fallback
    if (widget.element) {
        widget.element.hidden = !show;
        widget.element.style.display = show ? "" : "none";
    }
    if (widget.inputEl) {
        widget.inputEl.hidden = !show;
        widget.inputEl.style.display = show ? "" : "none";
    }
}

function setComboOptions(widget, values, fallbackValue, preferKeepCurrent = true) {
    if (!widget || !Array.isArray(values) || values.length === 0) return;
    if (!widget.options) widget.options = {};
    widget.options.values = [...values];

    if (!preferKeepCurrent || !values.includes(widget.value)) {
        widget.value = values.includes(fallbackValue) ? fallbackValue : values[0];
    }
}

function getStatusBadge(status, errorDetails) {
    switch (status) {
        case "installed":
            return {
                text: "🟢 Ready",
                color: "#2e7d32",
                tooltip: "Engine dependencies and local checkpoints are ready.",
            };
        case "downloadable":
            return {
                text: "🟡 Auto-Download",
                color: "#e65100",
                tooltip: "Runtime ready; weights will download automatically on first run.",
            };
        case "missing_dependencies":
            return {
                text: "🔴 Missing Dependencies",
                color: "#c62828",
                tooltip: errorDetails || "Required Python package is missing from ComfyUI venv.",
            };
        default:
            return {
                text: "⚪ Setup Required",
                color: "#546e7a",
                tooltip: errorDetails || "Place checkpoint files under ComfyUI/models/TTS/.",
            };
    }
}

function updateStatusBadge(node, entry) {
    if (!entry) return;
    const badge = getStatusBadge(entry.status, entry.error_details);

    let statusWidget = node.widgets?.find((w) => w.name === "Engine Status");
    if (!statusWidget) {
        const el = document.createElement("div");
        el.className = "ttss_status_badge";
        el.style.padding = "3px 8px";
        el.style.marginTop = "2px";
        el.style.borderRadius = "4px";
        el.style.fontSize = "11px";
        el.style.fontWeight = "600";
        el.style.textAlign = "center";
        el.style.cursor = "help";
        el.style.userSelect = "none";

        statusWidget = node.addDOMWidget("Engine Status", "status_badge", el, {
            serialize: false,
            hideOnZoom: false,
        });
        statusWidget._badgeEl = el;
    }

    if (statusWidget._badgeEl) {
        statusWidget._badgeEl.textContent = `${badge.text} · ${entry.engine_id}`;
        statusWidget._badgeEl.style.backgroundColor = badge.color;
        statusWidget._badgeEl.style.color = "#ffffff";
        statusWidget._badgeEl.title = badge.tooltip;
    }
}

function resizeNodePreservingWidth(node) {
    const currentWidth = node.size && node.size[0] > 120 ? node.size[0] : 340;
    const computed = node.computeSize();
    node.setSize([Math.max(currentWidth, computed[0]), computed[1]]);
    if (app.graph) {
        app.graph.setDirtyCanvas(true, true);
    }
}

function findWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function syncTTSNode(node, catalog, preferKeepCurrent = true) {
    const engineWidget = findWidget(node, "engine");
    if (!engineWidget) return;
    const engineId = engineWidget.value;
    const entry = catalog?.engines?.[engineId];
    if (!entry) return;

    const modelWidget = findWidget(node, "model");
    const langWidget = findWidget(node, "language");
    const voiceWidget = findWidget(node, "voice");
    const visible = entry.visible_tts_widgets || ["model", "language", "voice"];

    // 1. Model dropdown
    if (modelWidget) {
        const showModel = visible.includes("model");
        setComboOptions(modelWidget, entry.models, entry.default_model, preferKeepCurrent);
        toggleWidget(modelWidget, showModel, node);
    }

    // 2. Language dropdown
    if (langWidget) {
        const showLang = visible.includes("language");
        setComboOptions(langWidget, entry.languages, entry.default_language, preferKeepCurrent);
        toggleWidget(langWidget, showLang, node);
    }

    // 3. Voice dropdown (with live Edge-TTS language filtering!)
    if (voiceWidget) {
        const showVoice = visible.includes("voice");
        let voiceList = entry.voices || [];
        if (entry.voices_by_language && langWidget) {
            const filtered = entry.voices_by_language[langWidget.value];
            if (Array.isArray(filtered) && filtered.length > 0) {
                voiceList = filtered;
            }
        }
        const fallbackVoice = voiceList.includes(entry.default_voice)
            ? entry.default_voice
            : voiceList[0];
        setComboOptions(voiceWidget, voiceList, fallbackVoice, preferKeepCurrent);
        toggleWidget(voiceWidget, showVoice, node);
    }

    updateStatusBadge(node, entry);
    resizeNodePreservingWidth(node);
}

function syncVoiceCloneNode(node, catalog, preferKeepCurrent = true) {
    const engineWidget = findWidget(node, "engine");
    if (!engineWidget) return;
    const engineId = engineWidget.value;
    const entry = catalog?.engines?.[engineId];
    if (!entry) return;

    const modelWidget = findWidget(node, "model");
    const langWidget = findWidget(node, "language");
    const promptWidget = findWidget(node, "prompt_text");
    const instructWidget = findWidget(node, "instruct_text");
    const visible = entry.visible_clone_widgets || ["model", "language", "prompt_text", "instruct_text"];

    if (modelWidget) {
        setComboOptions(modelWidget, entry.models, entry.default_model, preferKeepCurrent);
        toggleWidget(modelWidget, visible.includes("model"), node);
    }
    if (langWidget) {
        setComboOptions(langWidget, entry.languages, entry.default_language, preferKeepCurrent);
        toggleWidget(langWidget, visible.includes("language"), node);
    }
    if (promptWidget) {
        toggleWidget(promptWidget, visible.includes("prompt_text"), node);
    }
    if (instructWidget) {
        toggleWidget(instructWidget, visible.includes("instruct_text"), node);
    }

    updateStatusBadge(node, entry);
    resizeNodePreservingWidth(node);
}

function syncSTSNode(node, catalog, preferKeepCurrent = true) {
    const engineWidget = findWidget(node, "sts_engine");
    if (!engineWidget) return;
    const engineId = engineWidget.value;
    const entry = catalog?.engines?.[engineId];
    if (!entry) return;

    const presetWidget = findWidget(node, "preset");
    const stepsWidget = findWidget(node, "diffusion_steps");
    const visible = entry.visible_sts_widgets || ["preset", "diffusion_steps"];

    if (presetWidget) {
        setComboOptions(presetWidget, entry.models, entry.default_model, preferKeepCurrent);
        toggleWidget(presetWidget, visible.includes("preset"), node);
    }
    if (stepsWidget) {
        toggleWidget(stepsWidget, visible.includes("diffusion_steps"), node);
    }

    updateStatusBadge(node, entry);
    resizeNodePreservingWidth(node);
}

function syncNode(node, catalog, preferKeepCurrent = true) {
    const cls = node.comfyClass || node.type;
    if (cls === "TTSSTextToSpeech") {
        syncTTSNode(node, catalog, preferKeepCurrent);
    } else if (cls === "TTSSVoiceClone") {
        syncVoiceCloneNode(node, catalog, preferKeepCurrent);
    } else if (cls === "TTSSSpeechConversion") {
        syncSTSNode(node, catalog, preferKeepCurrent);
    }
}

function hookDynamicNode(node) {
    if (!node || !node.widgets) return;
    const cls = node.comfyClass || node.type;
    const engineWidgetName = cls === "TTSSSpeechConversion" ? "sts_engine" : "engine";

    const engineWidget = findWidget(node, engineWidgetName);
    if (engineWidget && !engineWidget._ttss_hooked) {
        engineWidget._ttss_hooked = true;
        const origCb = engineWidget.callback;
        engineWidget.callback = function (value) {
            this.value = value;
            if (origCb) origCb.apply(this, arguments);
            fetchCatalog().then((cat) => syncNode(node, cat, false));
        };
    }

    if (cls === "TTSSTextToSpeech") {
        const langWidget = findWidget(node, "language");
        if (langWidget && !langWidget._ttss_hooked) {
            langWidget._ttss_hooked = true;
            const origLangCb = langWidget.callback;
            langWidget.callback = function (value) {
                this.value = value;
                if (origLangCb) origLangCb.apply(this, arguments);
                fetchCatalog().then((cat) => syncTTSNode(node, cat, true));
            };
        }
    }

    fetchCatalog().then((cat) => {
        if (!cat) return;
        syncNode(node, cat, true);
        setTimeout(() => syncNode(node, cat, true), 50);
    });
}

const TARGET_NODES = new Set(["TTSSTextToSpeech", "TTSSVoiceClone", "TTSSSpeechConversion"]);

app.registerExtension({
    name: "ComfyUI-TTSS.DynamicUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!TARGET_NODES.has(nodeData.name)) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            hookDynamicNode(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            hookDynamicNode(this);
            return r;
        };

        const onAdded = nodeType.prototype.onAdded;
        nodeType.prototype.onAdded = function () {
            const r = onAdded ? onAdded.apply(this, arguments) : undefined;
            hookDynamicNode(this);
            return r;
        };
    },
    async afterConfigureGraph() {
        const cat = await fetchCatalog();
        if (!cat || !app.graph || !app.graph._nodes) return;
        for (const n of app.graph._nodes) {
            if (TARGET_NODES.has(n.comfyClass || n.type)) {
                hookDynamicNode(n);
            }
        }
    },
});
