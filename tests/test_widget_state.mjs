import assert from "node:assert/strict";

import {
    coerceBoolean,
    normalizeCombo,
    sanitizeAllWidgets,
} from "../js/toriigate_widget_state.js";

function widget(name, value, options = {}) {
    return { name, value, options };
}

function node(widgets, properties = {}) {
    return { widgets, properties };
}

function testBooleanStringCoercion() {
    assert.equal(coerceBoolean("false", true), false);
    assert.equal(coerceBoolean("0", true), false);
    assert.equal(coerceBoolean("true", false), true);
    assert.equal(coerceBoolean("1", false), true);
}

function testNodes20ComboObjectValue() {
    const runtime = widget("runtime", { value: "api_server", label: "API Server" }, {
        values: ["local_gguf", "api_server"],
    });

    assert.equal(normalizeCombo(node([runtime]), runtime, undefined), "api_server");
}

function testPersistedComboAndBooleanValuesAreRestored() {
    const graphNode = node(
        [
            widget("runtime", "bad_runtime", { values: ["local_gguf", "api_server"] }),
            widget("keep_model_alive", "false"),
        ],
        {
            toriigate_widget_values: {
                runtime: "api_server",
                keep_model_alive: false,
            },
        }
    );

    assert.equal(sanitizeAllWidgets(graphNode, "ToriiGate_LlamaCppVisionGenerate"), true);
    assert.equal(graphNode.widgets[0].value, "api_server");
    assert.equal(graphNode.widgets[1].value, false);
}

function testValidUserComboOverwritesPersistedValue() {
    const graphNode = node(
        [widget("runtime", "api_server", { values: ["local_gguf", "api_server"] })],
        { toriigate_widget_values: { runtime: "local_gguf" } }
    );

    assert.equal(
        sanitizeAllWidgets(graphNode, "ToriiGate_LlamaCppVisionGenerate", { fromUser: true }),
        false
    );
    assert.equal(graphNode.widgets[0].value, "api_server");
    assert.equal(graphNode.properties.toriigate_widget_values.runtime, "api_server");
}

function testMaxNewTokensRestoresPersistedValueInsteadOfMinimum() {
    const graphNode = node(
        [widget("max_new_tokens", 64)],
        { toriigate_widget_values: { max_new_tokens: 1024 } }
    );

    assert.equal(sanitizeAllWidgets(graphNode, "ToriiGate_LlamaCppVisionGenerate"), true);
    assert.equal(graphNode.widgets[0].value, 1024);
}

function testUserCanPersistMinimumMaxNewTokens() {
    const graphNode = node(
        [widget("max_new_tokens", 64)],
        { toriigate_widget_values: { max_new_tokens: 1024 } }
    );

    assert.equal(
        sanitizeAllWidgets(graphNode, "ToriiGate_LlamaCppVisionGenerate", { fromUser: true }),
        false
    );
    assert.equal(graphNode.widgets[0].value, 64);
    assert.equal(graphNode.properties.toriigate_widget_values.max_new_tokens, 64);
}

function testDrawPassOnlyRepairsNonFiniteNumbers() {
    const graphNode = node([
        widget("runtime", "bad_runtime", { values: ["local_gguf", "api_server"] }),
        widget("max_new_tokens", Number.NaN),
        widget("keep_model_alive", "false"),
    ]);

    assert.equal(
        sanitizeAllWidgets(graphNode, "ToriiGate_LlamaCppVisionGenerate", { nonFiniteOnly: true }),
        true
    );
    assert.equal(graphNode.widgets[0].value, "bad_runtime");
    assert.equal(graphNode.widgets[1].value, 1024);
    assert.equal(graphNode.widgets[2].value, "false");
}

testBooleanStringCoercion();
testNodes20ComboObjectValue();
testPersistedComboAndBooleanValuesAreRestored();
testValidUserComboOverwritesPersistedValue();
testMaxNewTokensRestoresPersistedValueInsteadOfMinimum();
testUserCanPersistMinimumMaxNewTokens();
testDrawPassOnlyRepairsNonFiniteNumbers();

console.log("widget state tests passed");
