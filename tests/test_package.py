import portfolio_intel


def test_package_version_matches_project_metadata() -> None:
    expected_version = "0.1.0"

    actual_version = portfolio_intel.__version__

    assert actual_version == expected_version
