from tempfile import NamedTemporaryFile

import pytest
from numpy import arange, concatenate, allclose
from pandas import date_range

from skdh import Pipeline
from skdh.io.base import handle_naive_timestamps


def test_in_pipeline(dummy_reader_class, dummy_process):
    rdr = dummy_reader_class()
    proc = dummy_process()

    p = Pipeline()
    p.add(rdr)
    p.add(proc)

    with NamedTemporaryFile(suffix=".abc") as tmpf:
        res = p.run(file=tmpf.name)

    assert res == {
        "Rdr": {"in_predict": True, "test_input": 5},
        "dummyprocess": {"a": 5, "test_output": 10.0},
    }


def test_handle_naive_timestamps():
    # Test that handle_naive_timestamps correctly applies timezone offset
    # Use a date without DST transition for simpler testing
    # Create naive timestamps that represent local time (US/Eastern = UTC-5 in winter)
    # The function should add the UTC offset to convert to UTC timestamps
    
    # Create timestamps as if they were recorded in local time
    # These are "naive" in the sense that they don't have timezone info
    # but represent local time values
    ts_naive = arange(0, 3600, 60, dtype=float)  # 1 hour of data at 1-minute intervals
    
    # The function adds the UTC offset to convert from local to UTC
    # For US/Eastern in winter (EST), the offset is -5 hours = -18000 seconds
    # So the function should ADD 18000 to convert local -> UTC
    ts_pred = handle_naive_timestamps(ts_naive.copy(), is_local=True, tz_name="US/Eastern")
    
    # Verify the offset was applied (should be +18000 for EST)
    # Note: The exact offset depends on the timestamp value passed to tz_localize
    # For timestamp 0 (1970-01-01), US/Eastern was EST (UTC-5)
    expected_offset = 18000.0  # 5 hours in seconds
    assert allclose(ts_pred - ts_naive, expected_offset)


class TestCheckInputFile:
    def test_none(self, dummy_reader_class):
        rdr = dummy_reader_class()
        # due to self in the predict method, dummy predict must be wrapped in conftest

        with pytest.raises(ValueError):
            rdr.predict(file=None)

    def test_not_exists(self, dummy_reader_class):
        rdr = dummy_reader_class()
        # due to self in the predict method, dummy predict must be wrapped in conftest

        with pytest.raises(FileNotFoundError):
            rdr.predict(file="test.file")

    def test_suffix_warn(self, dummy_reader_class):
        rdr = dummy_reader_class(ext_error="warn")
        # due to self in the predict method, dummy predict must be wrapped in conftest

        with NamedTemporaryFile(suffix=".cba") as tmpf:
            with pytest.warns(
                UserWarning, match=r"File extension \[.cba\] does not match expected"
            ):
                rdr.predict(file=tmpf.name)

    def test_suffix_raise(self, dummy_reader_class):
        rdr = dummy_reader_class(ext_error="raise")
        # due to self in the predict method, dummy predict must be wrapped in conftest

        with NamedTemporaryFile(suffix=".cba") as tmpf:
            with pytest.raises(
                ValueError, match=r"File extension \[.cba\] does not match expected"
            ):
                rdr.predict(file=tmpf.name)

    def test_suffix_skip(self, dummy_reader_class):
        rdr = dummy_reader_class(ext_error="skip")
        # due to self in the predict method, dummy predict must be wrapped in conftest

        with NamedTemporaryFile(suffix=".cba") as tmpf:
            kw = rdr.predict(file=tmpf.name, testkw="testkw")

            assert kw["file"] == tmpf.name
            assert kw["testkw"] == "testkw"
            # make sure the value in predict IS NOT set
            assert "in_predict" not in kw

    def test_pass_through_decorator(self, dummy_reader_class):
        rdr = dummy_reader_class(ext_error="raise")
        rdr._in_pipeline = True
        # due to self in the predict method, dummy predict must be wrapped in conftest

        with NamedTemporaryFile(suffix=".abc") as tmpf:
            kw, res = rdr.predict(file=tmpf.name, testkw="testkw")

            assert kw["file"] == tmpf.name
            assert kw["testkw"] == "testkw"
            # make sure the value in predict IS set
            assert "in_predict" in res
            assert res["in_predict"]
