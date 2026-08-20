import { app } from "../../scripts/app.js";
import {
    TARGET_NODES,
    isManagedWidget,
    migrateLegacyVisionValues,
    sanitizeAllWidgets,
    sanitizeGraphNodes,
} from "./toriigate_widget_state.js";

const CALLBACK_WRAPPED = Symbol("toriigateCallbackWrapped");

function markGraphDirty() {
    app.graph?.setDirtyCanvas(true, true);
}

function runSanitizer(node, nodeName, options = {}) {
    if (sanitizeAllWidgets(node, nodeName, options)) {
        markGraphDirty();
    }
}

function scheduleSanitizer(node, nodeName, options = {}) {
    setTimeout(() => runSanitizer(node, nodeName, options), 0);
}

function wrapWidgetCallback(node, nodeName, widget) {
    if (widget[CALLBACK_WRAPPED] || !isManagedWidget(nodeName, widget)) {
        return;
    }

    const originalCallback = widget.callback;
    widget.callback = function () {
        const result = originalCallback ? originalCallback.apply(this, arguments) : undefined;
        scheduleSanitizer(node, nodeName, { fromUser: true });
        return result;
    };
    widget[CALLBACK_WRAPPED] = true;
}

function wrapNodeWidgets(node, nodeName) {
    for (const widget of node.widgets ?? []) {
        wrapWidgetCallback(node, nodeName, widget);
    }
}

function installWidgetSanitizer(nodeType, nodeName) {
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
        if (onNodeCreated) {
            onNodeCreated.apply(this, arguments);
        }

        const node = this;
        node.__toriigateNodeName = nodeName;
        wrapNodeWidgets(node, nodeName);

        const onConfigure = node.onConfigure;
        node.onConfigure = function () {
            if (onConfigure) {
                onConfigure.apply(this, arguments);
            }
            if (nodeName === "ToriiGate_LlamaCppVisionGenerate") {
                migrateLegacyVisionValues(node, arguments[0]);
            }
            wrapNodeWidgets(node, nodeName);
            runSanitizer(node, nodeName);
        };

        const onAdded = node.onAdded;
        node.onAdded = function () {
            if (onAdded) {
                onAdded.apply(this, arguments);
            }
            wrapNodeWidgets(node, nodeName);
            scheduleSanitizer(node, nodeName);
        };

        const onDrawForeground = node.onDrawForeground;
        node.onDrawForeground = function () {
            if (onDrawForeground) {
                onDrawForeground.apply(this, arguments);
            }
            runSanitizer(node, nodeName, { nonFiniteOnly: true });
        };

        const onSerialize = node.onSerialize;
        node.onSerialize = function () {
            wrapNodeWidgets(node, nodeName);
            runSanitizer(node, nodeName);
            if (onSerialize) {
                return onSerialize.apply(this, arguments);
            }
        };

        scheduleSanitizer(node, nodeName);
        setTimeout(() => runSanitizer(node, nodeName), 100);
    };
}

app.registerExtension({
    name: "ComfyUI.ToriiGate.WidgetStateSanitizer",
    async setup() {
        if (app.__toriigateQueueSanitizerInstalled) {
            return;
        }

        const originalQueuePrompt = app.queuePrompt;
        if (typeof originalQueuePrompt === "function") {
            app.queuePrompt = async function () {
                if (sanitizeGraphNodes(app.graph)) {
                    markGraphDirty();
                }
                return originalQueuePrompt.apply(this, arguments);
            };
            app.__toriigateQueueSanitizerInstalled = true;
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (TARGET_NODES.has(nodeData.name)) {
            installWidgetSanitizer(nodeType, nodeData.name);
        }
    },
});
