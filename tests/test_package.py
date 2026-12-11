import inventory_optimization as iopt


def test_package_imports() -> None:
    assert iopt.__version__ == "2.0.0"


def test_modules_are_reachable_from_the_alias() -> None:
    assert callable(iopt.demand.read_contract)
    assert callable(iopt.meio.solve_gsm)
