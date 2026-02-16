import pandas as pd
import random
import string
from datetime import datetime, timedelta
import os

NUM_RECORDS = 25000
FRAUD_PERCENT = 0.1

locations = [
    "Hyderabad", "Delhi", "Mumbai", "Bangalore", "Chennai",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow"
]

devices = ["mobile", "desktop", "tablet", "emulator"]
banks = ["SBI", "HDFC", "ICICI", "AXIS", "PNB"]

data = []
used_utrs = set()

start_time = datetime.now() - timedelta(days=180)

def generate_unique_utr():
    while True:
        utr = "UTR" + "".join(random.choices(string.digits, k=12))
        if utr not in used_utrs:
            used_utrs.add(utr)
            return utr

for i in range(NUM_RECORDS):

    fraud = 1 if random.random() < FRAUD_PERCENT else 0
    utr_number = generate_unique_utr()

    random_time = start_time + timedelta(
        days=random.randint(0, 180),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59)
    )

    hour = random_time.hour

    if fraud:
        amount = random.randint(30000, 150000)
        hour = random.choice([0,1,2,3,4,23])
        device = random.choice(["emulator", "desktop"])
        random_time = random_time.replace(hour=hour)
    else:
        amount = random.randint(10, 25000)
        device = random.choice(["mobile", "tablet", "desktop"])

    sender_bank = random.choice(banks)
    receiver_bank = random.choice(banks)

    while receiver_bank == sender_bank:
        receiver_bank = random.choice(banks)

    data.append({
        "utr_number": utr_number,
        "sender_bank": sender_bank,
        "receiver_bank": receiver_bank,
        "location": random.choice(locations),
        "amount": amount,
        "device_type": device,
        "time": hour,
        "timestamp": random_time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": fraud
    })

df = pd.DataFrame(data)

os.makedirs("../dataset", exist_ok=True)
df.to_csv("../dataset/upi_transactions.csv", index=False)

print("✅ CSV dataset generated successfully")
print(df["label"].value_counts())
