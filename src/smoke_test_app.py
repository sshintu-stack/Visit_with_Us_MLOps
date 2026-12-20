"""Smoke test: run the Streamlit app headlessly with the committed model.

Fills the form with its default values, clicks Predict and fails if the
app raises an error or shows no prediction.
Run from the repository root:  python src/smoke_test_app.py
"""

import os
import sys

from streamlit.testing.v1 import AppTest


def main():
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")
    app = AppTest.from_file(app_path, default_timeout=60).run()
    if app.exception or app.error:
        sys.exit(f"App failed to start: {app.exception or app.error}")

    app.button[0].click().run()
    if app.exception or app.error:
        sys.exit(f"App failed to predict: {app.exception or app.error}")

    messages = [m.value for m in list(app.success) + list(app.warning)]
    if not messages:
        sys.exit("App did not show a prediction")

    print("SMOKE TEST PASSED")
    print("Prediction shown:", messages[0])


if __name__ == "__main__":
    main()
