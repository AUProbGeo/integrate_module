"""get_case_data downloads only the named files when filelist is given."""
import pytest

import integrate as ig
import integrate.integrate_io as io

CASES = ["DAUGAARD", "ESBJERG", "GRUSGRAV", "FANGEL", "HALD", "OERUM",
         "HJOELLUND", "HADERUP", "SOENDER_FELDING"]


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    """Record the files get_case_data would download; no network."""
    monkeypatch.chdir(tmp_path)
    urls = []
    monkeypatch.setattr(io, "download_file", lambda url, *a, **k: urls.append(url))
    return urls


@pytest.mark.parametrize("case", CASES)
def test_filelist_downloads_only_named_file(case, downloads):
    ig.get_case_data(case=case, filelist=["only_this.h5"], showInfo=-1)
    assert [u.rsplit("/", 1)[-1] for u in downloads] == ["only_this.h5"]


@pytest.mark.parametrize("case", CASES)
def test_no_filelist_downloads_default_files(case, downloads):
    ig.get_case_data(case=case, showInfo=-1)
    assert len(downloads) >= 3


def test_soender_felding_default_includes_shapefile(downloads):
    ig.get_case_data(case="SOENDER_FELDING", showInfo=-1)
    names = {u.rsplit("/", 1)[-1] for u in downloads}
    assert {"Sdr_Felding_delområde.%s" % e for e in ("shp", "shx", "dbf", "prj", "cpg")} <= names


@pytest.mark.parametrize("case", ["ESBJERG", "HADERUP"])
def test_gex_load_type_gives_one_data_file_per_gex(case, downloads):
    ig.get_case_data(case=case, loadType="gex", showInfo=-1)
    names = {u.rsplit("/", 1)[-1] for u in downloads}
    per_gex = [n for n in names if n.endswith(".h5") and "TX07" in n]
    assert len(per_gex) >= 2
    for n in per_gex:   # e.g. HADERUP_TX07_x_AVG.h5 or TX07_x_merged.h5 -> TX07_x.gex
        stem = "TX07" + n.split("TX07", 1)[1].rsplit("_", 1)[0]
        assert stem + ".gex" in names, n
