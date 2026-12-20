import pytest

from fraud_detection import train as train_module
from fraud_detection.data import make_synthetic, prepare


@pytest.fixture(scope="session")
def raw():
    return make_synthetic()


@pytest.fixture(scope="session")
def prepared(raw):
    return prepare(raw)


@pytest.fixture(scope="session")
def transactions(prepared):
    return prepared[0]


@pytest.fixture(scope="session")
def recipients(prepared):
    return prepared[1]


@pytest.fixture(scope="session", autouse=True)
def _throwaway_mlflow(tmp_path_factory):
    # Log test runs to a throwaway database, not the real experiment history.
    train_module.MLFLOW_TRACKING_URI = f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/test.db"


@pytest.fixture(scope="session")
def trained(transactions):
    return train_module.train(transactions, source="synthetic-test")


@pytest.fixture(scope="session")
def model(trained):
    return trained[0]


@pytest.fixture(scope="session")
def report(trained):
    return trained[1]


@pytest.fixture(scope="session")
def model_dir(trained, recipients, tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    train_module.save_all(*trained, path, recipients)
    return path


@pytest.fixture(scope="session")
def basic_dir(transactions, recipients, tmp_path_factory):
    """A transaction-only model, as the champion in review tests."""
    path = tmp_path_factory.mktemp("basic")
    trained = train_module.train(transactions, "synthetic-test", "basic")
    train_module.save_all(*trained, path, recipients)
    return path
