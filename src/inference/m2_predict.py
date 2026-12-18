import json
import os
import joblib
import pandas as pd

BASE = "outputs/milestone2"
ART = "artifacts/milestone2"


REQUIRED_FIELDS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType", "DepositType",
    "Agent", "Company", "CustomerType", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests"
]

DEFAULT_BOOKING = {
    "LeadTime": 30, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
    "ArrivalDateWeekNumber": 32, "ArrivalDateDayOfMonth": 10,
    "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
    "Adults": 2, "Children": 0, "Babies": 0,
    "Meal": "BB", "Country": "PRT", "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0,
    "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A", "DepositType": "No Deposit",
    "Agent": "NULL", "Company": "NULL", "CustomerType": "Transient",
    "RequiredCarParkingSpaces": 0, "TotalOfSpecialRequests": 0,
}


def predict_from_dict(payload: dict) -> dict:
    """Run ADR regression and IsCanceled classification on a single booking dict."""
    row = pd.DataFrame([payload])
    missing = [c for c in REQUIRED_FIELDS if c not in row.columns]
    if missing:
        raise ValueError("Missing booking-time input fields: " + ", ".join(missing))
    if not os.path.exists(os.path.join(BASE, "selected_models.json")):
        raise FileNotFoundError("Run Milestone 2 tuning first: python main.py m2-tune")
    reg = joblib.load(os.path.join(ART, "regression_selected.joblib"))
    clf = joblib.load(os.path.join(ART, "classification_selected.joblib"))
    adr = float(reg.predict(row)[0])
    cancel_prob = float(clf.predict_proba(row)[0, 1])
    return {
        "predicted_ADR": round(adr, 2),
        "cancellation_probability": round(cancel_prob, 4),
        "predicted_IsCanceled_at_0_50_threshold": int(cancel_prob >= 0.5)
    }


def predict_from_json(input_path):
    with open(input_path, encoding="utf-8") as f:
        payload = json.load(f)
    return predict_from_dict(payload)


def predict_interactive() -> dict:
    """Prompt the user in the terminal for a single booking sample with defaults."""
    print("Enter booking details (press Enter to accept default):")
    payload = {}
    for field, default in DEFAULT_BOOKING.items():
        raw = input(f"  {field} [{default}]: ").strip()
        if not raw:
            payload[field] = default
        elif isinstance(default, int):
            payload[field] = int(raw)
        else:
            payload[field] = raw
    return predict_from_dict(payload)
