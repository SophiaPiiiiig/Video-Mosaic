from main import mock_demo


def test_mock_demo(tmp_path):
    path = tmp_path / 'demo.ppm'
    mock_demo(str(path))
    assert path.read_bytes().startswith(b'P6\n320 180\n255\n')
