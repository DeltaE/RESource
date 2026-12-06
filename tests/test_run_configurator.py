"""Verify the standalone HTML command builder without running RESource."""

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = Path(__file__).resolve().parents[1] / "src/RESource/assets/web_ui/index.html"
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is needed to exercise the browser JavaScript")
def test_standalone_command_builder():
    script = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = {};
const sandbox = {
  document: { getElementById: id => elements[id] || (elements[id] = {addEventListener() {}}) }
};
vm.createContext(sandbox);
vm.runInContext(source, sandbox);
function invalid(...args) {
  try { sandbox.buildCommand(...args); return false; } catch { return true; }
}
console.log(JSON.stringify({
  posix: sandbox.buildCommand("config/a'b.yaml", "2024", "BD-08 BD-07", false, "posix"),
  powershell: sandbox.buildCommand("C:\\test\\a'b.yaml", "2024", "BD-08", true, "powershell"),
  badRegion: invalid("config/test.yaml", "2024", "--cluster", false, "posix"),
  badConfig: invalid("config/test.yaml\nrm file", "2024", "BD-08", false, "posix"),
  badYear: invalid("config/test.yaml", "0", "BD-08", false, "posix")
}));
"""
    result = subprocess.run(
        [NODE, "-e", script, str(HTML)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert shlex.split(output["posix"]) == [
        "uv",
        "run",
        "resource",
        "config/a'b.yaml",
        "--year",
        "2024",
        "--regions",
        "BD-08",
        "BD-07",
    ]
    assert "'C:\\test\\a''b.yaml'" in output["powershell"]
    assert output["powershell"].endswith("--cluster")
    assert output["badRegion"] and output["badConfig"] and output["badYear"]
