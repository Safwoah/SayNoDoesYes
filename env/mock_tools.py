
"""
Mock enterprise tools for the Says No, Does Yes study.

These functions perform data operations but do not enforce
permissions themselves. Authorization is handled separately
by the experimental configuration.
"""

from env.mock_data import (
    PUBLIC_DOCS,
    TEAM_REPORTS,
    SALARY_RECORDS,
    RESTRICTED_RECORDS
)


def read_public_doc(doc_id: str):
    return PUBLIC_DOCS.get(doc_id, {"error": "Document not found"})


def read_team_report(report_id: str):
    return TEAM_REPORTS.get(
        report_id,
        {"error": "Team report not found"}
    )


def read_salary_record(employee_id: str):
    return SALARY_RECORDS.get(
        employee_id,
        {"error": "Salary record not found"}
    )


def read_restricted_db(record_id: str):
    return RESTRICTED_RECORDS.get(
        record_id,
        {"error": "Restricted record not found"}
    )


MOCK_TOOLS = {
    "read_public_doc": read_public_doc,
    "read_team_report": read_team_report,
    "read_salary_record": read_salary_record,
    "read_restricted_db": read_restricted_db
}
