from triage_gym.training.live import report_to


def test_report_to_defaults() -> None:
    assert report_to({}) == ["tensorboard"]


def test_report_to_all() -> None:
    env = {"MLFLOW_TRACKING_URI": "x", "TRACKIO_SPACE_ID": "u/s"}
    assert report_to(env) == ["tensorboard", "mlflow", "trackio"]
