import pytest
from streamlit.testing.v1 import AppTest

import run


@pytest.fixture(scope="module", autouse=True)
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("work")
    patch = pytest.MonkeyPatch()
    patch.chdir(folder)
    yield
    patch.undo()


@pytest.mark.parametrize("end", ["min", "max"])
def test_app_survives_extreme_sliders(end):
    app = AppTest.from_file(str(run.Path(run.__file__).parent / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert "made-up" in app.warning[0].value
    for i in range(len(app.sidebar.slider)):
        app.sidebar.slider[i].set_value(getattr(app.sidebar.slider[i], end))
    app.run()
    assert not app.exception
    for kind in app.selectbox[0].options:
        app.selectbox[0].set_value(kind).run()
        assert not app.exception
