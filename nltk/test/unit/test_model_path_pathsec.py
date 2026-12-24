# Natural Language Toolkit: model import/export path sandbox tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Exploit regression tests for GHSA-8mgp-746c-j5xp (CWE-22/59/73).

Model import/export helpers used the builtin ``open()`` on caller-supplied
paths, so with pathsec enforcement on, the same outside-root path that
``pathsec.open()`` refuses was still read or written through the public
persistence APIs. Each test pairs the vulnerable API with a negative control
(``pathsec.open`` refusing the same path) and asserts that nothing is read or
written outside the sandbox.

The sandbox fixtures live in ``nltk/test/unit/conftest.py``; the outside target
is a fresh directory under ``$HOME``, never a temp dir.
"""

import inspect
import json
import os
import types

import pytest

import nltk.data
import nltk.pathsec as pathsec

_POSIX = os.name == "posix"

_GOLD = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def _negative_control(path, mode="w"):
    """The guarded helper refuses the very same path."""
    with pytest.raises(PermissionError):
        pathsec.open(str(path), mode)


def _tagger():
    from nltk.tag.perceptron import PerceptronTagger

    t = PerceptronTagger(load=False)
    t.model.weights = {"feat": {"NN": 1.0}}
    t.tagdict = {"the": "DT"}
    t.classes = {"NN", "DT"}
    return t


# --- TransitionParser.train / parse -------------------------------------------


def test_transitionparser_train_refuses_outside_modelfile(sandbox):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    target = sandbox / "stolen.model"
    _negative_control(target, "wb")
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.train([DependencyGraph(_GOLD)], str(target), verbose=False)
    assert not target.exists(), "TransitionParser.train wrote outside the sandbox"


def test_transitionparser_parse_refuses_outside_modelfile(sandbox, monkeypatch):
    from nltk.parse import DependencyGraph
    from nltk.parse import transitionparser

    planted = sandbox / "planted.model"
    planted.write_bytes(b"not a pickle")
    _negative_control(planted, "rb")

    reached = []
    monkeypatch.setattr(
        transitionparser,
        "allowlisted_pickle_load",
        lambda f, **kw: reached.append(f.read()),
    )
    parser = transitionparser.TransitionParser(
        transitionparser.TransitionParser.ARC_STANDARD
    )
    with pytest.raises(PermissionError):
        parser.parse([DependencyGraph("a\tNN\t0\tROOT\n")], str(planted))
    assert not reached, "TransitionParser.parse read a file outside the sandbox"


def test_transitionparser_in_sandbox_round_trip(restricted_sandbox):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    model = os.path.join(restricted_sandbox, "tp.model")
    gold = DependencyGraph(_GOLD)
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    parser.train([gold], model, verbose=False)
    assert len(parser.parse([gold], model)) == 1


# --- AveragedPerceptron.save / load -------------------------------------------


def test_averaged_perceptron_save_refuses_outside_path(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = sandbox / "weights.json"
    _negative_control(target)
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(target))
    assert not target.exists(), "AveragedPerceptron.save wrote outside the sandbox"


def test_averaged_perceptron_save_does_not_overwrite_outside_file(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    victim = sandbox / "victim.json"
    victim.write_text("ORIGINAL", encoding="utf-8")
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(victim))
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


def test_averaged_perceptron_load_refuses_outside_path(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    planted = sandbox / "planted.json"
    planted.write_text('{"secret": {"NN": 1.0}}', encoding="utf-8")
    _negative_control(planted, "r")
    ap = AveragedPerceptron()
    with pytest.raises(PermissionError):
        ap.load(str(planted))
    assert ap.weights == {}, "AveragedPerceptron.load read a file outside the sandbox"


def test_averaged_perceptron_in_sandbox_round_trip(restricted_sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    path = os.path.join(restricted_sandbox, "weights.json")
    AveragedPerceptron({"f": {"NN": 1.0}}).save(path)
    ap = AveragedPerceptron()
    ap.load(path)
    assert ap.weights == {"f": {"NN": 1.0}}


# --- PerceptronTagger.save_to_json / train / load_from_json --------------------


def test_save_to_json_refuses_outside_loc(sandbox):
    loc = sandbox / "model_dir"
    _negative_control(loc / "x.json")
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(loc))
    assert not loc.exists(), "save_to_json created a directory outside the sandbox"


def test_train_save_loc_refuses_outside_loc(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    loc = sandbox / "trained"
    with pytest.raises(PermissionError):
        PerceptronTagger(load=False).train(
            [[("today", "NN"), ("is", "VBZ")]], save_loc=str(loc), nr_iter=1
        )
    assert not loc.exists()


@pytest.mark.parametrize("lang", ["../../escape", "..", "a/b", "a\\b", "x\x00y"])
def test_save_to_json_refuses_path_shaped_lang(restricted_sandbox, lang):
    """``lang`` becomes part of each model filename; a traversal in it would walk
    out of the verified directory (CWE-22)."""
    loc = os.path.join(restricted_sandbox, "model_dir")
    with pytest.raises(ValueError):
        _tagger().save_to_json(lang=lang, loc=loc)
    assert not os.path.exists(loc)


def test_load_from_json_refuses_outside_loc(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    loc = sandbox / "model_dir"
    loc.mkdir()
    for attr, value in (("weights", {}), ("tagdict", {}), ("classes", ["NN"])):
        (loc / f"averaged_perceptron_tagger_eng.{attr}.json").write_text(
            json.dumps(value), encoding="utf-8"
        )
    with pytest.raises(PermissionError):
        PerceptronTagger(load=True, lang="eng", loc=str(loc))


def test_load_from_json_does_not_widen_the_sandbox(sandbox):
    """A caller-supplied private directory must never be added to
    ``nltk.data.path``: that disarmed validate_path for the whole process."""
    from nltk.tag.perceptron import PerceptronTagger

    loc = str(sandbox)
    before = list(nltk.data.path)
    try:
        PerceptronTagger(load=True, lang="eng", loc=loc)
    except Exception:
        pass
    assert list(nltk.data.path) == before
    with pytest.raises(PermissionError):
        pathsec.validate_path(os.path.join(loc, "anything"), context="probe")


def test_sandbox_widening_primitive_is_gone():
    import nltk.tag.perceptron as perceptron

    assert not hasattr(perceptron, "_authorize_private_dir")
    source = inspect.getsource(perceptron)
    assert "nltk.data.path.append" not in source


def test_default_save_dir_is_inside_a_data_root(restricted_sandbox):
    t = _tagger()
    save_dir = t.save_dir
    real = os.path.realpath(save_dir)
    assert real.startswith(os.path.realpath(restricted_sandbox) + os.sep)
    if _POSIX:
        assert (os.stat(real).st_mode & 0o077) == 0, "staging dir is not private"
    t.save_to_json(lang="eng")
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    loaded = PerceptronTagger(loc=FileSystemPathPointer(save_dir))
    assert loaded.model.weights == t.model.weights


@pytest.mark.skipif(not _POSIX, reason="hardlinks to outside inodes: POSIX")
def test_save_to_json_refuses_planted_hardlink(pathsec_sandbox):
    """A hardlink planted at a model filename inside the save dir must not let
    the save truncate/overwrite the outside inode it aliases (CWE-59)."""
    root, outside = pathsec_sandbox
    loc = root / "model_dir"
    loc.mkdir(mode=0o700)
    victim = outside / "victim"
    victim.write_text("ORIGINAL", encoding="utf-8")
    try:
        os.link(str(victim), str(loc / "averaged_perceptron_tagger_eng.weights.json"))
    except OSError:
        pytest.skip("hardlinks unavailable here")
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(loc))
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


# --- save_maxent_params / Maxent_NE_Chunker / punkt / sentiment ---------------


def test_save_punkt_params_refuses_outside_dir(sandbox):
    from nltk.tokenize.punkt import PunktParameters, save_punkt_params

    target = sandbox / "punkt_out"
    with pytest.raises(PermissionError):
        save_punkt_params(PunktParameters(), dir=str(target))
    assert not target.exists()


def test_save_punkt_params_default_is_private_in_root(restricted_sandbox):
    from nltk.tokenize.punkt import PunktParameters, save_punkt_params

    out = save_punkt_params(PunktParameters())
    assert os.path.realpath(out).startswith(os.path.realpath(restricted_sandbox))
    assert os.path.basename(out).startswith("nltk_punkt_params_")
    assert pathsec.is_private_dir(out)
    assert os.path.exists(os.path.join(out, "collocations.tab"))


def test_punkt_sources_do_not_write_to_shared_tmp():
    from nltk.tokenize import punkt

    for fn in (
        punkt.save_punkt_params,
        punkt.PunktTokenizer.save_params,
        punkt.PunktSentenceTokenizer.dump,
    ):
        src = inspect.getsource(fn)
        assert '"/tmp' not in src and "f\"/tmp" not in src
        assert "with open(" not in src


def test_sentiment_save_file_refuses_outside_path(sandbox):
    from nltk.sentiment.sentiment_analyzer import SentimentAnalyzer

    target = sandbox / "analyzer.pickle"
    with pytest.raises(PermissionError):
        SentimentAnalyzer().save_file({"x": 1}, str(target))
    assert not target.exists()


# --- native / subprocess tagger model paths -----------------------------------


def test_crf_set_model_file_refuses_outside_path(sandbox):
    from nltk.tag.crf import CRFTagger

    target = sandbox / "model.crf.tagger"
    target.write_bytes(b"stub")
    ct = object.__new__(CRFTagger)
    ct._tagger = types.SimpleNamespace(open=lambda p: pytest.fail("reached loader"))
    with pytest.raises(PermissionError):
        ct.set_model_file(str(target))


def test_crf_train_refuses_outside_path(sandbox):
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    target = sandbox / "trained.crf.tagger"
    with pytest.raises(PermissionError):
        CRFTagger().train([[("dog", "Noun"), ("runs", "Verb")]], str(target))
    assert not target.exists()


def test_stanford_tag_sents_refuses_outside_model(sandbox, monkeypatch):
    import nltk.tag.stanford as stanford

    target = sandbox / "english.tagger"
    target.write_bytes(b"stub")
    monkeypatch.setattr(stanford, "java", lambda *a, **k: pytest.fail("reached JVM"))
    tagger = object.__new__(stanford.StanfordPOSTagger)
    tagger._stanford_model = str(target)
    tagger._stanford_jar = "unused.jar"
    tagger._encoding = "utf8"
    tagger.java_options = "-mx1000m"
    with pytest.raises(PermissionError):
        tagger.tag_sents([["What", "is"]])


def test_hunpos_init_refuses_outside_model(sandbox, monkeypatch):
    import nltk.tag.hunpos as hunpos

    model = sandbox / "en_wsj.model"
    model.write_text("stub")
    monkeypatch.setattr(hunpos, "find_file", lambda p, **kw: p)
    monkeypatch.setattr(hunpos, "find_binary", lambda *a, **kw: "hunpos-tag")
    monkeypatch.setattr(hunpos, "Popen", lambda *a, **k: pytest.fail("spawned"))
    with pytest.raises(PermissionError):
        hunpos.HunposTagger(str(model))


# --- pathsec core: URL / blank / traversal shapes ------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "http://../../etc/passwd",
        "https://../../etc/passwd",
        "ftp://../../etc/passwd",
        "HTTP://../../etc/passwd",
        "  http://../../etc/passwd",
        "file://evil",
        "file:///etc/passwd?x=1",
        "file:///etc/passwd#frag",
    ],
)
def test_validate_path_rejects_url_scheme_traversal(restricted_sandbox, value):
    """``"://" in raw`` used to wave a URL straight through validate_path, while
    the kernel opens "http:/../../etc/passwd" as a relative traversal."""
    with pytest.raises(PermissionError):
        pathsec.validate_path(value, context="probe")


def test_validate_path_no_longer_waves_through_a_blank_path(restricted_sandbox):
    for blank in ("   ", "\t", " \t "):
        with pytest.raises(PermissionError):
            pathsec.validate_path(blank, context="probe")
    pathsec.validate_path("", context="probe")
    pathsec.validate_path(None, context="probe")


@pytest.mark.parametrize("prefix", ["../evil_", "a/b", "a\\b", "x\x00"])
def test_make_staging_dir_refuses_path_shaped_prefix(restricted_sandbox, prefix):
    with pytest.raises(ValueError):
        nltk.data.make_staging_dir(prefix=prefix)


@pytest.mark.skipif(not _POSIX, reason="hardened open is POSIX-only")
def test_pathsec_write_does_not_truncate_hardlinked_outside_inode(pathsec_sandbox):
    """O_TRUNC is deferred until the hardlink check: an in-root hardlink to an
    outside file must be refused WITHOUT zeroing the outside file first."""
    root, outside = pathsec_sandbox
    victim = outside / "victim"
    victim.write_text("ORIGINAL", encoding="utf-8")
    alias = root / "alias.json"
    try:
        os.link(str(victim), str(alias))
    except OSError:
        pytest.skip("hardlinks unavailable here")
    with pytest.raises(PermissionError):
        pathsec.open(str(alias), "w")
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


@pytest.mark.skipif(not _POSIX, reason="hardlinks: POSIX")
def test_validate_tool_path_refuses_a_hardlinked_file(restricted_sandbox):
    target = os.path.join(restricted_sandbox, "model.bin")
    with open(target, "w", encoding="utf-8") as handle:
        handle.write("weights")
    alias = os.path.join(restricted_sandbox, "alias.bin")
    try:
        os.link(target, alias)
    except OSError:
        pytest.skip("hardlinks unavailable here")
    with pytest.raises(PermissionError):
        pathsec.validate_tool_path(alias, context="probe")
    with pytest.raises(PermissionError):
        pathsec.validate_tool_path(alias, context="probe", for_write=True)
