export const NUMERIC_WIDGETS = {
    timeout: { default: 120, min: 5, max: 600, integer: false },
    n_ctx: { default: 8192, min: 1024, max: 131072, integer: true },
    n_gpu_layers: { default: -1, min: -1, max: 999, integer: true },
    n_threads: { default: 0, min: 0, max: 256, integer: true },
    max_pixels_mp: { default: 1, min: 0.1, max: 8, integer: false },
    max_new_tokens: { default: 1024, min: 64, max: 8192, integer: true },
    max_tokens: { default: 512, min: 16, max: 8192, integer: true },
    temperature: { default: 0.5, min: 0, max: 2, integer: false },
    seed: { default: 0, min: 0, max: 0xffffffff, integer: true },
};

export const COMBO_WIDGETS = {
    runtime: { default: "local_gguf", values: ["local_gguf", "api_server"] },
    chat_handler: { default: "auto", values: ["auto", "qwen35-vl", "qwen2.5-vl", "llava-1.5"] },
    decoding: { default: "sample", values: ["sample", "greedy_fast"] },
};

export const STRING_WIDGETS = {
    server_url: "http://127.0.0.1:8080",
    custom_model_name: "",
    prompt: "",
    system_prompt: "",
};

export const BOOLEAN_WIDGETS = {
    keep_model_alive: true,
    verbose: false,
    show_generation_progress: false,
};

export const VISION_LEGACY_WIDGETS = [
    "server_url",
    "model_name",
    "timeout",
    "custom_model_name",
    "prompt",
    "max_pixels_mp",
    "max_new_tokens",
    "temperature",
    "decoding",
    "seed",
];

export const TARGET_NODES = new Set([
    "ToriiGate_LlamaCppVisionGenerate",
    "ToriiGate_LlamaCppTextGenerate",
    "ToriiGate_Captioner",
]);

export const WIDGET_STATE_PROPERTY = "toriigate_widget_values";

function hasOwn(object, key) {
    return Object.prototype.hasOwnProperty.call(object, key);
}

function unwrapWidgetValue(value) {
    if (value && typeof value === "object") {
        if (hasOwn(value, "value")) {
            return value.value;
        }
        if (hasOwn(value, "label")) {
            return value.label;
        }
    }
    return value;
}

export function toFiniteNumber(value) {
    const unwrapped = unwrapWidgetValue(value);
    if (unwrapped === "" || unwrapped === null || unwrapped === undefined || typeof unwrapped === "boolean") {
        return null;
    }

    const number = Number(unwrapped);
    return Number.isFinite(number) ? number : null;
}

export function coerceStoredNumber(value, config) {
    const number = toFiniteNumber(value);
    if (number === null || number < config.min || number > config.max) {
        return null;
    }
    return config.integer ? Math.round(number) : number;
}

export function coerceBoolean(value, defaultValue) {
    const unwrapped = unwrapWidgetValue(value);
    if (typeof unwrapped === "boolean") {
        return unwrapped;
    }
    if (typeof unwrapped === "number" && Number.isFinite(unwrapped)) {
        return unwrapped !== 0;
    }
    if (typeof unwrapped === "string") {
        const normalized = unwrapped.trim().toLowerCase();
        if (["true", "1", "yes", "on"].includes(normalized)) {
            return true;
        }
        if (["false", "0", "no", "off", ""].includes(normalized)) {
            return false;
        }
    }
    return defaultValue;
}

export function getWidgetState(node) {
    if (!node.properties || typeof node.properties !== "object") {
        node.properties = {};
    }

    const state = node.properties[WIDGET_STATE_PROPERTY];
    if (!state || typeof state !== "object" || Array.isArray(state)) {
        node.properties[WIDGET_STATE_PROPERTY] = {};
    }
    return node.properties[WIDGET_STATE_PROPERTY];
}

function getStoredValue(node, widgetName) {
    const state = node?.properties?.[WIDGET_STATE_PROPERTY];
    if (!state || typeof state !== "object" || Array.isArray(state)) {
        return undefined;
    }
    return state[widgetName];
}

export function rememberWidgetValue(node, widgetName, value) {
    const state = getWidgetState(node);
    if (!Object.is(state[widgetName], value)) {
        state[widgetName] = value;
    }
}

export function getWidgetConfig(nodeName, widgetName) {
    const config = NUMERIC_WIDGETS[widgetName];
    if (!config) {
        return null;
    }

    if (nodeName === "ToriiGate_LlamaCppTextGenerate" && widgetName === "temperature") {
        return { ...config, default: 0.7 };
    }

    if (nodeName === "ToriiGate_Captioner" && widgetName === "max_new_tokens") {
        return { ...config, max: 4096 };
    }

    return config;
}

export function getWidgetValues(widget) {
    let values = widget?.options?.values ?? widget?.options?.items;
    if (typeof values === "function") {
        try {
            values = values(widget);
        } catch {
            values = null;
        }
    }
    if (!Array.isArray(values)) {
        return null;
    }
    return values.map(unwrapWidgetValue);
}

function coerceComboValue(value, values) {
    const unwrapped = unwrapWidgetValue(value);
    return values.includes(unwrapped) ? unwrapped : null;
}

export function normalizeNumber(value, config, options = {}) {
    const storedValue = coerceStoredNumber(options.storedValue, config);
    let number = toFiniteNumber(value);
    if (number === null) {
        number = storedValue ?? config.default;
    }

    const shouldRestoreMinimum =
        options.restoreMinimum &&
        number <= config.min &&
        (storedValue === null || storedValue > config.min) &&
        config.default > config.min;

    if (shouldRestoreMinimum) {
        number = storedValue ?? config.default;
    }

    number = Math.min(config.max, Math.max(config.min, number));
    return config.integer ? Math.round(number) : number;
}

export function normalizeCombo(node, widget, fallbackConfig) {
    const values = getWidgetValues(widget) ?? fallbackConfig?.values ?? [];
    if (!Array.isArray(values) || values.length === 0) {
        return widget.value;
    }

    const currentValue = coerceComboValue(widget.value, values);
    if (currentValue !== null) {
        return currentValue;
    }

    const storedValue = coerceComboValue(getStoredValue(node, widget.name), values);
    if (storedValue !== null) {
        return storedValue;
    }

    if (fallbackConfig?.default && values.includes(fallbackConfig.default)) {
        return fallbackConfig.default;
    }

    return values[0];
}

export function isValidComboValue(widget, value, fallbackConfig) {
    const values = getWidgetValues(widget) ?? fallbackConfig?.values;
    return Array.isArray(values) && coerceComboValue(value, values) !== null;
}

export function isManagedWidget(nodeName, widget) {
    return Boolean(
        getWidgetConfig(nodeName, widget.name) ||
        COMBO_WIDGETS[widget.name] ||
        getWidgetValues(widget) ||
        hasOwn(STRING_WIDGETS, widget.name) ||
        hasOwn(BOOLEAN_WIDGETS, widget.name)
    );
}

function sanitizeNumericWidgets(node, nodeName, options = {}) {
    let changed = false;
    for (const widget of node.widgets ?? []) {
        const config = getWidgetConfig(nodeName, widget.name);
        if (!config) {
            continue;
        }

        if (options.nonFiniteOnly && toFiniteNumber(widget.value) !== null) {
            continue;
        }

        const normalized = normalizeNumber(widget.value, config, {
            storedValue: getStoredValue(node, widget.name),
            restoreMinimum: !options.fromUser && !options.nonFiniteOnly && widget.name === "max_new_tokens",
        });
        if (!Object.is(widget.value, normalized)) {
            widget.value = normalized;
            changed = true;
        }
        rememberWidgetValue(node, widget.name, normalized);
    }
    return changed;
}

function sanitizeComboWidgets(node) {
    let changed = false;
    for (const widget of node.widgets ?? []) {
        const fallbackConfig = COMBO_WIDGETS[widget.name];
        const values = getWidgetValues(widget) ?? fallbackConfig?.values;
        if (!Array.isArray(values)) {
            continue;
        }

        const normalized = normalizeCombo(node, widget, fallbackConfig);
        if (!Object.is(widget.value, normalized)) {
            widget.value = normalized;
            changed = true;
        }
        rememberWidgetValue(node, widget.name, normalized);
    }
    return changed;
}

function sanitizeStringWidgets(node) {
    let changed = false;
    for (const widget of node.widgets ?? []) {
        if (!hasOwn(STRING_WIDGETS, widget.name)) {
            continue;
        }

        const unwrapped = unwrapWidgetValue(widget.value);
        const normalized =
            unwrapped === null || unwrapped === undefined
                ? STRING_WIDGETS[widget.name]
                : String(unwrapped);
        if (!Object.is(widget.value, normalized)) {
            widget.value = normalized;
            changed = true;
        }
    }
    return changed;
}

function sanitizeBooleanWidgets(node) {
    let changed = false;
    for (const widget of node.widgets ?? []) {
        if (!hasOwn(BOOLEAN_WIDGETS, widget.name)) {
            continue;
        }

        const storedValue = getStoredValue(node, widget.name);
        const defaultValue = typeof storedValue === "boolean" ? storedValue : BOOLEAN_WIDGETS[widget.name];
        const normalized = coerceBoolean(widget.value, defaultValue);
        if (!Object.is(widget.value, normalized)) {
            widget.value = normalized;
            changed = true;
        }
        rememberWidgetValue(node, widget.name, normalized);
    }
    return changed;
}

function setWidgetValue(node, name, value) {
    const widget = node?.widgets?.find((candidate) => candidate.name === name);
    if (widget) {
        widget.value = value;
    }
}

export function migrateLegacyVisionValues(node, serialized) {
    const values = serialized?.widgets_values;
    if (!Array.isArray(values) || values.length < VISION_LEGACY_WIDGETS.length) {
        return false;
    }

    const runtimeWidget = node?.widgets?.find((widget) => widget.name === "runtime");
    const decodingValue = values[VISION_LEGACY_WIDGETS.indexOf("decoding")];
    const looksLikeLegacyApiNode =
        typeof values[0] === "string" &&
        /^https?:\/\//.test(values[0]) &&
        !isValidComboValue(runtimeWidget, values[0], COMBO_WIDGETS.runtime) &&
        COMBO_WIDGETS.decoding.values.includes(decodingValue);

    if (!looksLikeLegacyApiNode) {
        return false;
    }

    setWidgetValue(node, "runtime", "api_server");
    for (let i = 0; i < VISION_LEGACY_WIDGETS.length; i++) {
        setWidgetValue(node, VISION_LEGACY_WIDGETS[i], values[i]);
    }
    return true;
}

export function sanitizeAllWidgets(node, nodeName, options = {}) {
    if (!node?.widgets) {
        return false;
    }

    const numericChanged = sanitizeNumericWidgets(node, nodeName, options);
    if (options.nonFiniteOnly) {
        return numericChanged;
    }

    const comboChanged = sanitizeComboWidgets(node);
    const stringChanged = sanitizeStringWidgets(node);
    const booleanChanged = sanitizeBooleanWidgets(node);
    return numericChanged || comboChanged || stringChanged || booleanChanged;
}

export function getNodeName(node) {
    return node?.__toriigateNodeName ?? node?.comfyClass ?? node?.type;
}

export function sanitizeGraphNodes(graph) {
    let changed = false;
    for (const node of graph?._nodes ?? graph?.nodes ?? []) {
        const nodeName = getNodeName(node);
        if (!TARGET_NODES.has(nodeName)) {
            continue;
        }

        changed = sanitizeAllWidgets(node, nodeName) || changed;
    }
    return changed;
}
