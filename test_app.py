import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import app as scamshield_app


class ScamShieldAppTests(unittest.TestCase):
    def setUp(self):
        self.original_database_path = scamshield_app.DATABASE_PATH
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.test_database_path = Path(self.temporary_directory.name) / "test_scamshield.db"
        scamshield_app.DATABASE_PATH = self.test_database_path
        scamshield_app.initialize_database()
        self.client = scamshield_app.app.test_client()

    def tearDown(self):
        scamshield_app.DATABASE_PATH = self.original_database_path
        self.temporary_directory.cleanup()

    @staticmethod
    def make_job_data(title="Test Customer Support Specialist"):
        return {
            "title": title,
            "location": "New York, NY",
            "department": "Customer Support",
            "salary_range": "50000-60000",
            "company_profile": "An established technology company.",
            "description": "Help customers resolve account questions.",
            "requirements": "Clear written communication and patience.",
            "benefits": "Health insurance and paid leave.",
            "telecommuting": "0",
            "has_company_logo": "1",
            "has_questions": "0",
            "employment_type": "Full-Time",
            "required_experience": "Mid-Senior level",
            "required_education": "Bachelor Degree",
            "industry": "Internet",
            "function": "Customer Service",
        }

    def get_history_rows(self):
        connection = sqlite3.connect(self.test_database_path)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(
                """
                SELECT id, job_title, submitted_data, prediction, created_at
                FROM prediction_history
                ORDER BY id
                """
            ).fetchall()
        finally:
            connection.close()

    def test_homepage_loads_successfully(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ScamShield", response.data)
        self.assertIn(b"Check Job", response.data)

    def test_history_page_loads_with_empty_state(self):
        response = self.client.get("/history")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No prediction history yet", response.data)

    def test_valid_submission_returns_a_supported_prediction(self):
        response = self.client.post("/", data=self.make_job_data())

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            b"Genuine Job" in response.data or b"Potential Fraud" in response.data
        )

    def test_prediction_is_saved_correctly_in_sqlite(self):
        submitted_data = self.make_job_data("SQLite Saved Record Test")
        response = self.client.post("/", data=submitted_data)
        rows = self.get_history_rows()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["job_title"], submitted_data["title"])
        self.assertEqual(json.loads(row["submitted_data"]), submitted_data)
        self.assertIn(row["prediction"], ("Genuine Job", "Potential Fraud"))
        self.assertTrue(row["created_at"])
        self.assertIn(row["prediction"].encode(), response.data)

    def test_history_displays_saved_prediction(self):
        job_data = self.make_job_data("History Display Test")
        prediction_response = self.client.post("/", data=job_data)
        prediction_label = next(
            label
            for label in ("Genuine Job", "Potential Fraud")
            if label.encode() in prediction_response.data
        )

        response = self.client.get("/history")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"History Display Test", response.data)
        self.assertIn(prediction_label.encode(), response.data)

    def test_multiple_predictions_can_be_stored(self):
        titles = ["Multiple Prediction Test A", "Multiple Prediction Test B"]
        for title in titles:
            response = self.client.post("/", data=self.make_job_data(title))
            self.assertEqual(response.status_code, 200)

        rows = self.get_history_rows()
        history_response = self.client.get("/history")

        self.assertEqual(len(rows), 2)
        for title in titles:
            self.assertIn(title, [row["job_title"] for row in rows])
            self.assertIn(title.encode(), history_response.data)

    def test_missing_binary_selection_is_handled_gracefully(self):
        job_data = self.make_job_data()
        del job_data["has_company_logo"]

        response = self.client.post("/", data=job_data)

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose Yes or No", response.data)
        self.assertEqual(len(self.get_history_rows()), 0)

    def test_invalid_binary_selection_is_handled_gracefully(self):
        job_data = self.make_job_data()
        job_data["telecommuting"] = "sometimes"

        response = self.client.post("/", data=job_data)

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose Yes or No", response.data)
        self.assertEqual(len(self.get_history_rows()), 0)

    def test_invalid_request_does_not_crash_application(self):
        response = self.client.post("/", data={})
        homepage_response = self.client.get("/")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(homepage_response.status_code, 200)
        self.assertEqual(len(self.get_history_rows()), 0)


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ScamShieldAppTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(
        "\nTEST SUMMARY: "
        f"{passed}/{result.testsRun} passed, "
        f"{len(result.failures)} failures, "
        f"{len(result.errors)} errors."
    )
    return result.wasSuccessful()


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)
