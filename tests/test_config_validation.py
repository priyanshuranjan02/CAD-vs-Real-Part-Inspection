"""Strict configuration validation: ranges, types, unknown keys, files, CLI behaviour.

The ranges in config_schema.RULES are validity limits, not tuned recommendations. Invalid values must
raise ConfigError with an actionable message; nothing is silently replaced by a default.
"""
import dataclasses
import json

import pytest

import evaluate
import inspect_parts
from cadinspect import Config, ConfigError
from cadinspect.config_schema import RULES
from cadinspect.detector import DEFAULT_CONFIG_PATH, resolve_config

FIELDS = {f.name for f in dataclasses.fields(Config)}
NUMERIC = [n for n, r in RULES.items() if r.kind in ("int", "float") and n != "rotations_deg"]
INTS = [n for n in NUMERIC if RULES[n].kind == "int"]


def bounds(name):
    r = RULES[name]
    return r.lo, r.hi


# ----------------------------------------------------------------------------- schema <-> dataclass
def test_every_config_field_has_a_rule_and_vice_versa():
    assert set(RULES) == FIELDS


def test_shipped_default_json_is_valid_and_identical_to_the_dataclass_defaults():
    assert Config.from_file(DEFAULT_CONFIG_PATH) == Config()
    raw = json.loads(DEFAULT_CONFIG_PATH.read_text())
    assert set(raw) - {"_comment"} == FIELDS          # no stale keys, no missing keys


def test_default_values_themselves_satisfy_their_rules():
    for f in dataclasses.fields(Config):
        if f.name == "rotations_deg":
            continue
        Config(**{f.name: f.default})                  # would raise if a default violated its own rule


# ----------------------------------------------------------------------------- accepted values
# a field's extreme value can conflict with a related field's default; give the partner a compatible value
PARTNER = {"search_radius_min": {"search_radius_max": 500}, "search_radius_max": {"search_radius_min": 1}, "global_rotation_step_deg": {"global_rotation_max_deg": 30},
           "alignment_coarse_size": {"work_size": 10000}, "work_size": {"alignment_coarse_size": 100}}


@pytest.mark.parametrize("name", NUMERIC)
def test_closed_bounds_are_accepted(name):
    lo, hi = bounds(name)
    r = RULES[name]
    for v, is_open in ((lo, r.lo_open), (hi, r.hi_open)):
        if v is None or is_open:
            continue
        v = int(v) if r.kind == "int" else float(v)
        cfg = Config(**{name: v, **PARTNER.get(name, {})})
        assert getattr(cfg, name) == v


def test_rotations_accepted_forms_and_normalisation():
    assert Config.from_dict({"rotations_deg": [-90, 0, 90]}).rotations_deg == (-90, 0, 90)
    assert isinstance(Config.from_dict({"rotations_deg": [0, 5.5]}).rotations_deg, tuple)
    assert Config(rotations_deg=list(range(-30, 31))).rotations_deg[0] == -30      # 61 angles = the maximum
    assert Config.from_dict({"rotations_deg": [0]}).rotations_deg == (0,)           # "no per-part rotation"


def test_integral_floats_are_accepted_for_integer_fields_and_normalised():
    cfg = Config.from_dict({"orientation_bins": 16.0, "search_radius_max": 20.0})
    assert cfg.orientation_bins == 16 and type(cfg.orientation_bins) is int
    assert type(cfg.search_radius_max) is int


def test_ints_are_accepted_for_float_fields_and_normalised():
    cfg = Config.from_dict({"edge_ratio_threshold": 1})
    assert cfg.edge_ratio_threshold == 1.0 and type(cfg.edge_ratio_threshold) is float


def test_comment_keys_are_ignored():
    assert Config.from_dict({"_comment": "hello", "_note": 3, "work_size": 1500}).work_size == 1500


# ----------------------------------------------------------------------------- rejected values
@pytest.mark.parametrize("name", NUMERIC)
def test_values_beyond_the_range_are_rejected_with_the_field_name(name):
    lo, hi = bounds(name)
    r = RULES[name]
    bad = []
    if lo is not None:
        bad.append(lo - (1 if r.kind == "int" else 1e-6))
        if r.lo_open:
            bad.append(lo)                              # open bound: the bound itself is invalid
    if hi is not None:
        bad.append(hi + (1 if r.kind == "int" else 1e-6))
        if r.hi_open:
            bad.append(hi)
    for v in bad:
        with pytest.raises(ConfigError) as e:
            Config.from_dict({name: v})
        msg = str(e.value)
        assert f"'{name}'" in msg and "Allowed:" in msg and "default" in msg, msg


@pytest.mark.parametrize("name", NUMERIC)
@pytest.mark.parametrize("bad", ["5", None, True, False, [1], {"a": 1}, float("nan"), float("inf"), float("-inf")],
                         ids=["str", "None", "True", "False", "list", "dict", "nan", "inf", "-inf"])
def test_wrong_types_and_non_finite_numbers_are_rejected(name, bad):
    with pytest.raises(ConfigError, match=f"'{name}'"):
        Config.from_dict({name: bad})


@pytest.mark.parametrize("name", INTS)
def test_fractional_values_are_rejected_for_integer_fields(name):
    lo, hi = bounds(name)
    with pytest.raises(ConfigError, match="whole number"):
        Config.from_dict({name: (lo + 0.5)})


@pytest.mark.parametrize("bad", [0, 1, "true", "false", None, [True]])
def test_boolean_field_requires_a_real_boolean(bad):
    with pytest.raises(ConfigError, match="global_alignment"):
        Config.from_dict({"global_alignment": bad})


@pytest.mark.parametrize("bad,why", [
    ([], "must not be empty"), ("0,10", "non-empty list"), (None, "non-empty list"), (5, "non-empty list"),
    ([0, 0, 10], "unique"), ([0, 91], "too large"), ([-91, 0], "too small"), ([0, float("nan")], "finite"),
    ([0, "10"], "expected a number"), ([0, [10]], "expected a number"), ([True], "expected a number"),
    (list(range(62)), "at most 61"),
])
def test_invalid_rotation_lists(bad, why):
    with pytest.raises(ConfigError, match=why):
        Config.from_dict({"rotations_deg": bad})


def test_cross_field_constraints():
    with pytest.raises(ConfigError, match="search_radius_min.*must not exceed.*search_radius_max"):
        Config(search_radius_min=30, search_radius_max=10)
    with pytest.raises(ConfigError, match="global_rotation_step_deg.*must not exceed"):
        Config(global_rotation_max_deg=2.0, global_rotation_step_deg=3.0)
    with pytest.raises(ConfigError, match="alignment_coarse_size.*must not exceed.*work_size"):
        Config(work_size=300, alignment_coarse_size=400)
    Config(global_rotation_max_deg=30, global_rotation_step_deg=0.25)               # the densest grid (241 angles) is allowed
    Config(global_rotation_max_deg=0.0, global_rotation_step_deg=1.0)               # max 0 disables rotation: step unused


# ----------------------------------------------------------------------------- unknown keys / structure
def test_unknown_key_is_rejected_with_a_suggestion():
    with pytest.raises(ConfigError) as e:
        Config.from_dict({"edge_ratio_thresold": 0.9})
    assert "edge_ratio_thresold" in str(e.value) and "did you mean 'edge_ratio_threshold'" in str(e.value)


def test_unknown_key_without_close_match_is_still_rejected():
    with pytest.raises(ConfigError, match="unknown configuration key 'zzz_qqq'"):
        Config.from_dict({"zzz_qqq": 1})


def test_all_problems_are_reported_together():
    with pytest.raises(ConfigError) as e:
        Config.from_dict({"edge_ratio_thresold": 1, "orientation_bins": 0, "work_size": -1, "global_alignment": "no"})
    msg = str(e.value)
    assert "(4 problems)" in msg and msg.count("\n  - ") == 4


@pytest.mark.parametrize("bad", [[], None, "x", 3, [("work_size", 1)]])
def test_non_mapping_input_is_rejected(bad):
    with pytest.raises(ConfigError, match="JSON object"):
        Config.from_dict(bad)


def test_direct_construction_and_replace_are_validated_too():
    with pytest.raises(ConfigError):
        Config(work_size=-1)
    with pytest.raises(ConfigError):
        dataclasses.replace(Config(), edge_ratio_threshold=5.0)


def test_error_type_is_a_value_error():
    assert issubclass(ConfigError, ValueError)


def test_invalid_values_are_never_replaced_by_defaults():
    with pytest.raises(ConfigError):
        Config.from_dict({"edge_ratio_threshold": -5})  # raises; there is no fall-through to 0.62


# ----------------------------------------------------------------------------- files
def test_from_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Config.from_file(tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        Config.from_file(tmp_path / "bad.json")
    (tmp_path / "arr.json").write_text("[1, 2]")
    with pytest.raises(ConfigError, match="JSON object"):
        Config.from_file(tmp_path / "arr.json")
    (tmp_path / "bytes.json").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ConfigError, match="not valid JSON"):
        Config.from_file(tmp_path / "bytes.json")
    (tmp_path / "range.json").write_text('{"work_size": 5}')
    with pytest.raises(ConfigError) as e:
        Config.from_file(tmp_path / "range.json")
    assert "work_size" in str(e.value) and "range.json" in str(e.value)       # names the offending file


def test_from_file_roundtrip(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"_comment": "x", "work_size": 1500, "rotations_deg": [-10, 0, 10]}))
    cfg = Config.from_file(p)
    assert cfg.work_size == 1500 and cfg.rotations_deg == (-10, 0, 10) and cfg.edge_ratio_threshold == 0.62


def test_resolve_config_explicit_file_must_exist(tmp_path):
    assert resolve_config(None) == Config()
    with pytest.raises(ConfigError, match="not found"):
        resolve_config(tmp_path / "missing.json")        # an explicitly requested file is never silently replaced


# ----------------------------------------------------------------------------- command-line tools
@pytest.mark.parametrize("main,extra", [(inspect_parts.main, ["--data"]), (evaluate.main, ["--data"])])
def test_cli_rejects_invalid_or_missing_config_with_exit_code_2(main, extra, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"edge_ratio_thresold": 0.9, "work_size": -5}))
    out = ["--out", str(tmp_path / "o")]
    rc = main([*extra, str(tmp_path), "--config", str(bad), *out])
    err = capsys.readouterr().err
    assert rc == 2 and "error: Invalid configuration (2 problems)" in err and "did you mean" in err
    rc = main([*extra, str(tmp_path), "--config", str(tmp_path / "missing.json"), *out])
    assert rc == 2 and "not found" in capsys.readouterr().err        # not silently replaced by the defaults
    assert not (tmp_path / "o").exists()                              # nothing was processed
