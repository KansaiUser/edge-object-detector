"""Tests for the Node-RED flow (flows/detections-dashboard.json).

The structure tests need nothing but Python. The behaviour tests run the flow's
"dashboard state" function in Node.js, with a stand-in for Node-RED's context, env and
clock; they are skipped when `node` is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

FLOW = Path(__file__).resolve().parents[1] / "flows" / "detections-dashboard.json"
NODE = shutil.which("node")

CONFIG_TYPES = {"tab", "mqtt-broker", "ui-base", "ui-page", "ui-group", "ui-theme"}

# Output order of the "dashboard state" function.
DEVICES, STATUS, OBJECTS, PEOPLE, FPS, INFERENCE, MODEL, TABLE, CHART, DEVICE_TABLE = range(10)


@pytest.fixture(scope="module")
def flow():
    return json.loads(FLOW.read_text())


@pytest.fixture(scope="module")
def nodes(flow):
    return {n["id"]: n for n in flow}


def state_node(nodes):
    return nodes["edgedet-state"]


# ---- structure ------------------------------------------------------------------------------


def test_ids_are_unique(flow):
    ids = [n["id"] for n in flow]
    assert len(ids) == len(set(ids))


def test_every_wire_points_to_an_existing_node(flow, nodes):
    for n in flow:
        for output in n.get("wires", []):
            for target in output:
                assert target in nodes, f"{n['id']} is wired to missing node {target}"


def test_flow_nodes_are_on_the_tab_and_config_nodes_are_global(flow):
    tabs = {n["id"] for n in flow if n["type"] == "tab"}
    assert len(tabs) == 1
    for n in flow:
        if n["type"] in CONFIG_TYPES:
            assert "z" not in n, n["id"]
        else:
            assert n.get("z") in tabs, n["id"]


def test_dashboard_references_resolve(flow, nodes):
    for n in flow:
        if n["type"].startswith("ui-") and n["type"] not in CONFIG_TYPES:
            assert nodes[n["group"]]["type"] == "ui-group", n["id"]
        if n["type"] == "ui-group":
            assert nodes[n["page"]]["type"] == "ui-page"
        if n["type"] == "ui-page":
            assert nodes[n["ui"]]["type"] == "ui-base"
            assert nodes[n["theme"]]["type"] == "ui-theme"


def test_function_outputs_match_wires(nodes):
    state = state_node(nodes)
    assert state["outputs"] == len(state["wires"]) == len(state["outputLabels"]) == 10


def test_broker_and_topic_come_from_environment(flow, nodes):
    broker = next(n for n in flow if n["type"] == "mqtt-broker")
    assert broker["broker"] == "${MQTT_HOST}"
    assert broker["port"] == "${MQTT_PORT}"
    mqtt_in = next(n for n in flow if n["type"] == "mqtt in")
    assert mqtt_in["topic"] == "${MQTT_TOPIC}"
    # Raw text: the function parses it, so an empty (cleared) retained message is no error.
    assert mqtt_in["datatype"] == "utf8"


def test_flow_holds_no_credentials(flow):
    for n in flow:
        assert "credentials" not in n


# ---- behaviour (Node.js) ----------------------------------------------------------------------

HARNESS = r"""
const fs = require("fs");
const flow = JSON.parse(fs.readFileSync(process.argv.at(-1), "utf8"));
const steps = JSON.parse(fs.readFileSync(0, "utf8"));
const fn = flow.find((n) => n.id === "edgedet-state");
const run = new Function("msg", "context", "env", "node", "Date", "Buffer", fn.func);

const store = {};
const context = { get: (k) => store[k], set: (k, v) => { store[k] = v; } };
const env = { get: (k) => (k === "STALE_AFTER_S" ? "5" : undefined) };
const warnings = [];
const node = { warn: (m) => warnings.push(m) };
let now = 1_000_000;
const FakeDate = { now: () => now };

const results = steps.map((step) => {
    now += (step.advance_s || 0) * 1000;
    const msg = { topic: step.topic, payload: step.payload };
    return run(msg, context, env, node, FakeDate, Buffer);
});
process.stdout.write(JSON.stringify({ results, warnings }));
"""


def detections(device="cam-1", counts=None, fps=12.5):
    counts = {"person": 2, "car": 1} if counts is None else counts
    dets = [
        {
            "class_id": 0,
            "class_name": name,
            "confidence": 0.876,
            "bbox": {"x1": 1, "y1": 2, "x2": 30, "y2": 40},
        }
        for name, n in counts.items()
        for _ in range(n)
    ]
    return {
        "topic": f"edgedet/{device}/detections",
        "payload": json.dumps(
            {
                "schema": "edgedet.detections/1",
                "device_id": device,
                "frame_id": 1,
                "timestamp": "2026-11-29T10:00:00.000Z",
                "source": "camera:0",
                "frame": {"width": 1280, "height": 720},
                "model": {
                    "name": "yolo26n-320",
                    "backend": "onnxruntime",
                    "input_size": [320, 320],
                },
                "inference_ms": 14.2,
                "fps": fps,
                "count": len(dets),
                "counts": counts,
                "detections": dets,
            }
        ),
    }


def status(device="cam-1", state="online", reason=None):
    body = {
        "schema": "edgedet.status/1",
        "device_id": device,
        "state": state,
        "timestamp": None,
        "version": "0.1.0",
        "source": "camera:0",
        "model": {"name": "yolo26n-320", "backend": "onnxruntime", "input_size": [320, 320]},
    }
    if reason:
        body["reason"] = reason
    return {"topic": f"edgedet/{device}/status", "payload": json.dumps(body)}


def stats(device="cam-1"):
    return {
        "topic": f"edgedet/{device}/stats",
        "payload": json.dumps(
            {
                "schema": "edgedet.stats/1",
                "device_id": device,
                "timings_ms": {"inference": {"p50": 14.0, "p95": 21.4}},
            }
        ),
    }


def tick(advance_s=1.0):
    return {"topic": "tick", "advance_s": advance_s}


def run_steps(steps):
    if NODE is None:
        pytest.skip("Node.js (node) is not installed")
    proc = subprocess.run(
        [NODE, "-e", HARNESS, str(FLOW)],
        input=json.dumps(steps),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    out = json.loads(proc.stdout)
    return out["results"], out["warnings"]


def payload(result, output):
    return result[output]["payload"]


def test_live_detector_is_rendered_on_tick():
    results, _ = run_steps([status(), detections(), stats(), tick(0.5)])
    # The first message from a new device updates the dropdown and selects it.
    assert results[0][DEVICES] == {
        "options": [{"label": "cam-1", "value": "cam-1"}],
        "payload": "cam-1",
    }
    # MQTT messages only update the state; nothing is rendered until the tick.
    assert all(o is None for o in results[1])
    r = results[3]
    assert payload(r, STATUS) == "🟢 online"
    assert payload(r, PEOPLE) == "2"
    assert payload(r, OBJECTS) == "person 2 · car 1"
    assert payload(r, FPS) == "12.5 fps"
    assert payload(r, INFERENCE) == "14 ms (p95 21 ms)"
    assert payload(r, MODEL) == "yolo26n-320 · onnxruntime · camera:0"
    assert len(payload(r, TABLE)) == 3
    assert payload(r, TABLE)[0] == {
        "Object": "person",
        "Confidence": "88 %",
        "Box (x1, y1, x2, y2)": "1, 2, 30, 40",
    }
    assert r[CHART] == [{"topic": "people", "payload": 2}, {"topic": "all objects", "payload": 3}]
    assert payload(r, DEVICE_TABLE) == [
        {"Device": "cam-1", "State": "🟢 online", "FPS": "12.5", "Last frame": "0.5 s ago"}
    ]


def test_empty_frame_is_still_live():
    results, _ = run_steps([detections(counts={}), tick()])
    r = results[-1]
    assert payload(r, STATUS) == "🟢 online"
    assert payload(r, OBJECTS) == "nothing"
    assert payload(r, PEOPLE) == "0"
    assert payload(r, TABLE) == []


def test_detector_that_goes_quiet_is_flagged_stale():
    results, _ = run_steps([status(), detections(), tick(4.0), tick(8.0)])
    assert payload(results[2], STATUS) == "🟢 online"
    r = results[3]
    assert payload(r, STATUS) == "🟠 no frames for 12 s"
    # Old detections are not shown as "now".
    assert payload(r, PEOPLE) == "—"
    assert payload(r, TABLE) == []
    assert r[CHART] is None


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ("shutdown", "🔴 offline (shutdown)"),
        ("connection lost", "🔴 offline (connection lost)"),
    ],
)
def test_offline_status_wins_over_recent_frames(reason, text):
    results, _ = run_steps([detections(), status(state="offline", reason=reason), tick(0.1)])
    r = results[-1]
    assert payload(r, STATUS) == text
    assert payload(r, OBJECTS) == "—"
    assert payload(r, MODEL) == "yolo26n-320 · onnxruntime · camera:0"


def test_frames_after_offline_mean_online_again():
    results, _ = run_steps(
        [status(state="offline", reason="shutdown"), tick(1), detections(), tick(0.2)]
    )
    assert payload(results[-1], STATUS) == "🟢 online"


def test_retained_status_without_frames():
    results, _ = run_steps([status(), tick()])
    assert payload(results[-1], STATUS) == "🟢 online, waiting for frames"


def test_nothing_received_yet():
    results, _ = run_steps([tick()])
    r = results[0]
    assert payload(r, STATUS) == "⚪ waiting for data"
    assert payload(r, DEVICE_TABLE) == []


def test_device_selection_switches_view_and_clears_chart():
    results, _ = run_steps(
        [
            detections("cam-b", counts={"person": 1}),
            detections("cam-a", counts={"car": 4}),
            tick(0.1),
            {"topic": "select", "payload": "cam-a"},
        ]
    )
    # cam-b came first and stays selected; the list is sorted.
    assert results[1][DEVICES] == {
        "options": [{"label": "cam-a", "value": "cam-a"}, {"label": "cam-b", "value": "cam-b"}],
        "payload": "cam-b",
    }
    assert payload(results[2], PEOPLE) == "1"
    r = results[3]
    assert payload(r, OBJECTS) == "car 4"
    assert r[CHART][0] == {"payload": []}
    assert [row["Device"] for row in payload(r, DEVICE_TABLE)] == ["cam-a", "cam-b"]


def test_cleared_retained_status_removes_the_device():
    results, _ = run_steps(
        [
            status("cam-a"),
            status("cam-b"),
            {"topic": "edgedet/cam-a/status", "payload": ""},
            tick(),
        ]
    )
    assert results[2][DEVICES] == {
        "options": [{"label": "cam-b", "value": "cam-b"}],
        "payload": "cam-b",
    }
    assert [row["Device"] for row in payload(results[3], DEVICE_TABLE)] == ["cam-b"]


def test_bad_messages_are_ignored():
    results, warnings = run_steps(
        [
            {"topic": "edgedet/cam-1/detections", "payload": "not json"},
            {"topic": "edgedet/cam-1/detections", "payload": json.dumps({"schema": "other/1"})},
            {"topic": "edgedet/cam-1/unknown", "payload": "{}"},
            {"topic": "short", "payload": "{}"},
            tick(),
        ]
    )
    assert results[:4] == [None, None, None, None]
    assert payload(results[4], DEVICE_TABLE) == []
    assert warnings == ["ignoring a message that is not JSON on edgedet/cam-1/detections"]


def test_topic_prefix_with_several_levels():
    msg = detections("cam-1")
    msg["topic"] = "site-a/cams/cam-1/detections"
    results, _ = run_steps([msg, tick()])
    assert payload(results[1], STATUS) == "🟢 online"
