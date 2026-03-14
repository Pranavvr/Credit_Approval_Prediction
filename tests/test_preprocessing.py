import pandas as pd

from credit_approval.features.preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor,
)


def test_build_preprocessor():
    preprocessor = build_preprocessor()
    assert preprocessor is not None


def test_preprocessor_fit_transform():
    df = pd.DataFrame(
        [
            {
                "person_age": 25,
                "person_income": 50000,
                "person_emp_length": 3.0,
                "loan_amnt": 12000,
                "loan_int_rate": 10.5,
                "loan_percent_income": 0.24,
                "cb_person_cred_hist_length": 4,
                "person_home_ownership": "RENT",
                "loan_intent": "EDUCATION",
                "loan_grade": "B",
                "cb_person_default_on_file": "N",
            },
            {
                "person_age": 32,
                "person_income": 72000,
                "person_emp_length": None,
                "loan_amnt": 15000,
                "loan_int_rate": None,
                "loan_percent_income": 0.21,
                "cb_person_cred_hist_length": 6,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "MEDICAL",
                "loan_grade": "C",
                "cb_person_default_on_file": "Y",
            },
        ]
    )

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed.shape[0] == len(df)