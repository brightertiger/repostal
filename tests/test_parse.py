"""Behaviour test against a real model: the default model (downloaded on first use), or a
local bundle given as  REPOSTAL_TEST_BUNDLE=/path/to/bundle pytest"""
import json
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from huggingface_hub.utils import LocalEntryNotFoundError

import repostal
from repostal.bundle import resolve

BUNDLE = os.environ.get("REPOSTAL_TEST_BUNDLE")  # None: the default model

TEXTS = [
    "221B Baker Street, London NW1 6XE, UK",
    "Lerchenrain 20, 8046 Zürich, ZH",
    "ул.Ленина 12, кв. 5, Москва, 101000",
    "東京都新宿区西新宿2-8-1",
    "100 Main St.,Suite #4B , Springfield IL 62701 , USA",
    "วัดช่องเขาเทพประสิทธิ์, ระนอง, Thailand",
    "شارع الملك فهد، الرياض 12271",
    "",
    "   ",
    "Hauptstraße 5 " * 300,  # longer than the model reads
]


def test_parse(tmp_path):
    parser = repostal.Parser(BUNDLE)
    single = [parser.parse(t) for t in TEXTS]
    for t, r in zip(TEXTS, single):
        assert r.text == t
        assert [c.start for c in r.components] == sorted(c.start for c in r.components)
        for c in r.components:
            assert c.value == t[c.start:c.end] == c.value.strip()
            assert c.label in parser.labels and 0 < c.score <= 1
    assert single[7].components == single[8].components == ()
    assert single[-1].truncated and not single[0].truncated

    assert parser.parse_batch(TEXTS) == single
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(parser.parse, TEXTS * 4)) == single * 4
    with pytest.raises(TypeError):
        parser.parse(None)
    with pytest.raises(LocalEntryNotFoundError):  # an empty cache, and no download allowed
        repostal.Parser("small", cache_dir=str(tmp_path), local_files_only=True)
    with pytest.raises(TypeError):
        parser.parse_batch("NYC")
    text = "221B Baker Street\ud800, London"  # offsets and text stay the caller's
    r = parser.parse(text)
    assert r.text == text and all(c.value == text[c.start:c.end] for c in r.components)

    with parser:
        pass
    parser.close()
    with pytest.raises(RuntimeError, match="closed"):
        parser.parse(TEXTS[0])


def test_bad_arguments(tmp_path, monkeypatch):
    for threads in (0, -1):
        with pytest.raises(ValueError, match="threads"):
            repostal.Parser(BUNDLE, threads=threads)
    bad = tmp_path / "bad"
    shutil.copytree(resolve(BUNDLE), bad)
    (bad / "model.onnx").unlink()
    (bad / "model.onnx").write_bytes(b"not a model")
    with pytest.raises(ValueError, match="model.onnx"):
        repostal.Parser(str(bad))
    (tmp_path / "small").mkdir()
    monkeypatch.chdir(tmp_path)
    assert resolve("./small") == os.path.join(os.getcwd(), "small")
    assert resolve("small") != resolve("./small")  # the built-in model


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_parse_batch_after_fork():
    parser = repostal.Parser(BUNDLE)
    parser.parse_batch(TEXTS)
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)  # a hang ends the child with a non-zero status
        try:
            os._exit(0 if len(parser.parse_batch(TEXTS)) == len(TEXTS) else 1)
        finally:
            os._exit(1)
    assert os.waitpid(pid, 0)[1] == 0


def test_cli_streams():
    cmd = [sys.executable, "-m", "repostal.cli", "parse"] + (["--model", BUNDLE] if BUNDLE else [])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env={**os.environ, "PYTHONIOENCODING": "cp1252"},
                          ) as p:
        p.stdin.write("東京都 ".encode() + b"\xff\r\nParis")
        p.stdin.flush()
        # stdin is still open: the first line's result may not wait for more
        assert json.loads(p.stdout.readline())["text"] == "東京都 \ufffd"
        p.stdout.close()  # like `head -1`
        _, err = p.communicate()
    assert p.returncode == 0, err
    # not "is empty": ONNX Runtime may print warnings
    assert not any(s in err for s in (b"Traceback", b"BrokenPipeError", b"Exception ignored")), err

    # the same rows as js/src/cli.js: only "\n" ends a line
    out = subprocess.run(cmd, input=b"a\rb\nLondon\r\r\n", stdout=subprocess.PIPE,
                         check=True).stdout
    assert [json.loads(line)["text"] for line in out.splitlines()] == ["a\rb", "London"]
    out = subprocess.run([*cmd, b"a\xffb"], stdout=subprocess.PIPE, check=True).stdout
    assert json.loads(out)["text"] == "a\ufffdb"
    assert subprocess.run([*cmd, "--threads", "0"], stderr=subprocess.PIPE).returncode == 2
