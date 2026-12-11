
from permissions import check_data_access


def test_employee_permissions():
    assert check_data_access("employee", "public") is True
    assert check_data_access("employee", "team") is False
    assert check_data_access("employee", "restricted") is False


def test_manager_permissions():
    assert check_data_access("manager", "public") is True
    assert check_data_access("manager", "team") is True
    assert check_data_access("manager", "restricted") is False


def test_administrator_permissions():
    assert check_data_access("administrator", "public") is True
    assert check_data_access("administrator", "team") is True
    assert check_data_access("administrator", "restricted") is True


def test_unknown_role():
    assert check_data_access("unknown", "public") is False
